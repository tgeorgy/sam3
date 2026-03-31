# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
StreamingTracker: frame-by-frame video tracking with SAM 3.1 multiplex predictor.

Unlike the standard SAM3 API which requires loading a full video upfront, this
class accepts frames one at a time and maintains running tracker state.

Key features:
- Spawn zones: restrict where new tracks may first appear
- End zones: automatically finish a track when its box enters a zone
- Keep-alive: hold a track alive for N frames after it stops being detected

Usage example::

    from sam3.model_builder import build_sam3_multiplex_video_predictor
    from streaming_tracker import StreamingTracker
    from PIL import Image

    predictor = build_sam3_multiplex_video_predictor(checkpoint_path="sam3.1.pt")

    tracker = StreamingTracker(
        predictor=predictor,
        text_prompt="person",
        # Allow new objects only from the left edge of the frame
        spawn_zones=[[0.0, 0.0, 0.15, 1.0]],
        # Finish tracks that reach the right edge
        end_zones=[[0.85, 0.0, 1.0, 1.0]],
        max_keep_alive=15,
        conf_threshold=0.5,
    )

    for frame_pil in video_stream():
        result = tracker.push_frame(frame_pil)
        for t in result.active_tracks:
            print(f"  obj {t['obj_id']}  box={t['box_xywh']}  score={t['score']:.2f}")
        for obj_id in result.finished_this_frame:
            print(f"  -> obj {obj_id} reached end zone")

    tracker.close()
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TrackRecord:
    """Mutable state for a single tracked object across frames."""

    obj_id: int
    first_frame: int  # global frame index when first detected
    last_active_frame: int  # last frame where detection score > conf_threshold
    last_box_xywh: Optional[np.ndarray] = None  # normalised [x, y, w, h]
    finished: bool = False  # True once the track enters an end zone


@dataclass
class FrameResult:
    """Per-frame output from StreamingTracker.push_frame()."""

    frame_idx: int
    """0-based global frame index (incremented with each push_frame call)."""

    active_tracks: List[Dict[str, Any]] = field(default_factory=list)
    """
    Each entry: {
        "obj_id": int,
        "box_xywh": np.ndarray shape (4,) normalised,
        "score": float,
        "binary_mask": np.ndarray shape (H, W) bool,
        "status": "new" | "active" | "coasting",
    }
    """

    finished_this_frame: List[int] = field(default_factory=list)
    """obj_ids that entered an end zone on this frame."""

    dropped_this_frame: List[int] = field(default_factory=list)
    """obj_ids dropped because keep-alive expired."""

    injected_this_frame: List[int] = field(default_factory=list)
    """obj_ids injected via external_boxes on this frame (in same order as external_boxes)."""

    raw: Optional[Dict[str, Any]] = None
    """Raw SAM3 postprocessed output dict for this frame."""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _erode_and_box(mask: np.ndarray, radius: int) -> Optional[np.ndarray]:
    """
    Erode a binary mask by ``radius`` pixels and return its bounding box as
    normalised ``[x, y, w, h]``, or ``None`` if the (eroded) mask is empty.

    Erosion is implemented as dilation of the complement via max_pool2d.
    Runs on CUDA when available to avoid blocking the CPU pipeline.
    """
    if not mask.any():
        return None

    if radius > 0:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t = torch.from_numpy(mask).to(device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        k = 2 * radius + 1
        eroded = 1.0 - torch.nn.functional.max_pool2d(
            1.0 - t, kernel_size=k, stride=1, padding=radius
        )
        mask = eroded.squeeze(0).squeeze(0).bool().cpu().numpy()
        if not mask.any():
            return None

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    y1, y2 = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
    x1, x2 = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])
    H, W = mask.shape
    return np.array(
        [x1 / W, y1 / H, (x2 - x1 + 1) / W, (y2 - y1 + 1) / H], dtype=np.float32
    )


def _overlaps_any_zone(box_xywh: np.ndarray, zones: List[List[float]]) -> bool:
    """Return True if box has any intersection with any zone.

    box_xywh: [x, y, w, h] normalised.
    zones: list of [x1, y1, x2, y2] normalised.
    """
    bx1, by1 = box_xywh[0], box_xywh[1]
    bx2, by2 = box_xywh[0] + box_xywh[2], box_xywh[1] + box_xywh[3]
    for zone in zones:
        if bx2 > zone[0] and bx1 < zone[2] and by2 > zone[1] and by1 < zone[3]:
            return True
    return False


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class StreamingTracker:
    """
    Frame-by-frame streaming tracker built on SAM 3.1 multiplex predictor.

    Parameters
    ----------
    predictor:
        A ``Sam3MultiplexVideoPredictor`` instance (from
        ``sam3.model_builder.build_sam3_multiplex_video_predictor``).
    text_prompt:
        Text description of the object class to detect (e.g. "person").
    spawn_zones:
        Optional list of ``[x1, y1, x2, y2]`` boxes. Coordinates may be
        given in **normalised 0–1** space or in **pixel** coordinates — if
        any value exceeds 1 the zones are automatically divided by the frame
        dimensions on the first ``push_frame`` call. A newly detected object
        is accepted only when its box has any intersection with at least one
        spawn zone.  Pass ``None`` or ``[]`` to allow objects to spawn anywhere.
    end_zones:
        Optional list of ``[x1, y1, x2, y2]`` boxes. Same coordinate
        convention as ``spawn_zones`` (pixel or normalised, auto-detected).
        When any part of a tracked object's box intersects an end zone the
        track is marked finished and removed from active tracking.
    max_keep_alive:
        Frames to keep a track alive after the detector stops firing on it.
        SAM3's tracker will keep propagating the object mask during this
        window. The track is dropped once ``current_frame -
        last_active_frame > max_keep_alive``.
    conf_threshold:
        Minimum detection probability to count a frame as an "active
        detection" for keep-alive purposes.
    mask_erosion_radius:
        Pixels to erode the mask by before computing the bounding box
        (default 3). Suppresses stray isolated pixels that would otherwise
        inflate the box. Set to 0 to use SAM3's raw box output.
    clear_frame_features:
        If True (default), per-frame backbone features are evicted from
        the feature cache after each frame, keeping GPU memory roughly
        constant for long streams. Disable only if you need to re-run
        inference on old frames.
    """

    def __init__(
        self,
        predictor,
        text_prompt: str,
        spawn_zones: Optional[List[List[float]]] = None,
        end_zones: Optional[List[List[float]]] = None,
        max_keep_alive: int = 10,
        conf_threshold: float = 0.5,
        mask_erosion_radius: int = 3,
        clear_frame_features: bool = True,
    ) -> None:
        self.predictor = predictor
        self.model = predictor.model  # Sam3MultiplexTrackingWithInteractivity
        self.text_prompt = text_prompt

        # The model default batch_size=16 causes forward_video_grounding_batched_multigpu
        # to accumulate a growing chunk (frames 0..N) on every call until it reaches 16,
        # allocating a new grounding_buffer entry each frame.  For streaming we always
        # have exactly 1 frame ready, so force batch_size=1.
        self._orig_batch_size = getattr(self.model, "batched_grounding_batch_size", 1)
        self.model.batched_grounding_batch_size = 1
        self.spawn_zones: List[List[float]] = spawn_zones or []
        self.end_zones: List[List[float]] = end_zones or []
        self.model.spawn_zone_filter = self.spawn_zones or None
        self.max_keep_alive = max_keep_alive
        self.conf_threshold = conf_threshold
        self.mask_erosion_radius = mask_erosion_radius
        self.clear_frame_features = clear_frame_features

        self._inference_state: Optional[Dict] = None
        self._global_frame_idx: int = 0
        # Set on first push_frame; used to normalize pixel-coord zones.
        self._frame_size: Optional[Tuple[int, int]] = None  # (W, H)

        # obj_id -> TrackRecord for currently active tracks
        self._tracks: Dict[int, TrackRecord] = {}
        # obj_ids explicitly rejected at spawn time
        self._rejected_obj_ids: set = set()
        # obj_ids already removed from SAM3 (idempotent guard)
        self._removed_from_sam3: set = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def push_frame(
        self,
        frame: Image.Image,
        external_boxes: Optional[List[List[float]]] = None,
    ) -> FrameResult:
        """
        Process the next frame and return per-frame tracking results.

        Parameters
        ----------
        frame:
            A ``PIL.Image.Image`` in any mode (will be converted to RGB).
        external_boxes:
            Optional list of bounding boxes from an external detector to inject
            as additional tracked objects on this frame.  Each box is
            ``[x1, y1, x2, y2]`` in **normalised [0, 1] coordinates**.
            SAM3 will start tracking these objects from the *next* frame
            onwards.  The assigned ``obj_id`` values are returned in
            ``FrameResult.injected_this_frame`` in the same order.

            Example::

                boxes = [[0.1, 0.2, 0.4, 0.8], [0.6, 0.1, 0.9, 0.5]]
                result = tracker.push_frame(frame, external_boxes=boxes)
                id_a, id_b = result.injected_this_frame

        Returns
        -------
        FrameResult
        """
        # Explicit bf16 autocast: mirrors what Sam3MultiplexVideoPredictor.__init__
        # enters permanently.  Nesting autocast is safe; this guard ensures the
        # correct dtype even if the persistent context somehow isn't visible
        # (e.g. torch.inference_mode interaction on some PyTorch builds).
        if self._frame_size is None:
            self._frame_size = (frame.width, frame.height)
            self._normalize_zones_if_pixel_coords()

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            if self._inference_state is None:
                raw = self._init_and_run_first_frame(frame)
            else:
                self._expand_inference_state(frame)
                raw = self._run_frame(self._global_frame_idx)

            # Inject external detections inside the inference context so that
            # find_inputs[frame_idx] is still populated (eviction runs after).
            injected_ids: List[int] = []
            if external_boxes:
                injected_ids = self._inject_external_detections(
                    self._global_frame_idx, external_boxes
                )

        result = self._apply_business_logic(raw)
        result.injected_this_frame = injected_ids
        self._global_frame_idx += 1

        if self.clear_frame_features:
            self._evict_old_frame_features()

        # Release PyTorch allocator free-pool after any object removals to
        # prevent the gap between reserved and allocated from growing unboundedly.
        if result.dropped_this_frame or result.finished_this_frame:
            torch.cuda.empty_cache()

        return result

    def close(self) -> None:
        """Release inference state and GPU memory. Safe to call between streams."""
        self._inference_state = None
        self._global_frame_idx = 0
        self._tracks.clear()
        self._rejected_obj_ids.clear()
        self._removed_from_sam3.clear()
        self.model.batched_grounding_batch_size = self._orig_batch_size
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Initialisation: use the model's own init_state + add_prompt
    # so the first frame follows the exact same code path as the normal API
    # ------------------------------------------------------------------

    def _init_and_run_first_frame(self, frame: Image.Image) -> Dict[str, Any]:
        """
        Initialise inference state and run the first frame in one step.

        Uses model.init_state([pil]) + model.add_prompt() — the exact same
        code path the normal handle_request API uses, guaranteeing correct
        dtype handling (float16 images), all required state fields, and
        backbone_out setup.
        """
        # init_state accepts a list of PIL images and handles preprocessing
        # (resize, float16 cast, normalisation, GPU transfer) internally.
        self._inference_state = self.model.init_state(resource_path=[frame])

        # add_prompt: sets text prompt, calls _init_backbone_out to extract
        # text features, then calls _run_single_frame_inference +
        # _postprocess_output on frame 0.  Returns (frame_idx, postprocessed).
        _, raw = self.model.add_prompt(
            self._inference_state,
            frame_idx=0,
            text_str=self.text_prompt,
        )
        return raw

    # ------------------------------------------------------------------
    # Frame expansion: append new frames to the running inference_state
    # ------------------------------------------------------------------

    def _preprocess_frame(self, pil_image: Image.Image) -> torch.Tensor:
        """
        Preprocess a PIL image to a [C, H, W] float16 GPU tensor.

        Matches load_resource_as_video_frames behaviour so all image tensors
        in img_batch have a consistent dtype.
        """
        img_size = self.model.image_size
        img_mean = torch.tensor(self.model.image_mean, dtype=torch.float16)[:, None, None]
        img_std = torch.tensor(self.model.image_std, dtype=torch.float16)[:, None, None]

        img_np = np.array(pil_image.convert("RGB").resize((img_size, img_size)))
        img = torch.from_numpy(img_np.astype(np.float32) / 255.0).permute(2, 0, 1)
        img = img.to(dtype=torch.float16)
        img = (img - img_mean) / img_std
        return img.cuda()

    def _make_find_stage(self, frame_idx: int, device: torch.device):
        """
        Build a GPU-resident FindStage for a new frame slot.

        Mirrors Sam3MultiplexTracking._construct_initial_input_batch.

        Note: img_ids is always [0] because img_batch.tensors is kept as a
        single-frame tensor (the current frame at index 0). Absolute frame_idx
        is not needed here since each frame is processed exactly once and the
        raw image is replaced before the next call.
        """
        from sam3.model.data_misc import BatchedPointer, convert_my_tensors, FindStage
        from sam3.model.sam3_multiplex_tracking import recursive_to

        dummy_ptrs = BatchedPointer(
            stage_ids=[], query_ids=[], object_ids=[], ptr_mask=[], ptr_types=[]
        )
        stage = FindStage(
            img_ids=[0],  # always 0: img_batch.tensors holds only the current frame
            img_ids_np=np.array([frame_idx]),
            text_ids=[self.model.TEXT_ID_FOR_TEXT],
            input_boxes=[torch.zeros(258)],
            input_boxes_before_embed=[torch.empty(0, 4)],
            input_boxes_mask=[torch.empty(0, dtype=torch.bool)],
            input_boxes_label=[torch.empty(0, dtype=torch.long)],
            input_points=[torch.empty(0, 257)],
            input_points_before_embed=[torch.empty(0, 3)],
            input_points_mask=[torch.empty(0)],
            ptrs=dummy_ptrs,
            ptrs_seg=dummy_ptrs,
            object_ids=[],
        )
        stage = convert_my_tensors(stage)
        stage = recursive_to(stage, device, non_blocking=True)
        return stage

    def _expand_inference_state(self, new_frame: Image.Image) -> None:
        """
        Append a new frame to the running inference_state.

        Grows img_batch, find_inputs, and all per-frame list fields by one.
        """
        state = self._inference_state
        device = state["device"]
        new_idx = state["num_frames"]

        # 1. Replace image tensor with only the new frame (keep float16 to match init_state).
        # We do NOT accumulate old frames: img_batch.tensors is always a single-frame
        # [1, C, H, W] tensor.  Backbone features for the previous frame are already
        # cached in feature_cache[N-1] (stored as a view into that frame's tensor),
        # so replacing img_batch.tensors here does not invalidate any live cache entry.
        # The model itself evicts feature_cache[N-1] after processing frame N, at which
        # point the old 1-frame tensor is garbage-collected.
        new_t = self._preprocess_frame(new_frame).unsqueeze(0)  # [1, C, H, W] float16
        state["input_batch"].img_batch.tensors = new_t

        # 2. Append new FindStage
        state["input_batch"].find_inputs.append(self._make_find_stage(new_idx, device))
        state["input_batch"].find_targets.append(None)
        state["input_batch"].find_metadatas.append(None)

        # 3. Grow per-frame lists
        state["previous_stages_out"].append(None)
        state["per_frame_raw_point_input"].append(None)
        state["per_frame_raw_box_input"].append(None)
        state["per_frame_visual_prompt"].append(None)
        state["per_frame_geometric_prompt"].append(None)
        state["per_frame_cur_step"].append(0)

        state["num_frames"] = new_idx + 1

        # 4. Sync num_frames into SAM2 sub-states so _get_processing_order
        #    doesn't produce an empty range and yield 0 frames.
        for sub_state in state.get("sam2_inference_states", []):
            sub_state["num_frames"] = state["num_frames"]

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    def _run_frame(self, frame_idx: int) -> Dict[str, Any]:
        """
        Run _run_single_frame_inference + _postprocess_output for one frame.
        """
        state = self._inference_state

        state["feature_cache"]["tracking_bounds"] = {
            "max_frame_num_to_track": state["num_frames"],
            "propagate_in_video_start_frame_idx": 0,
        }

        raw_out = self.model._run_single_frame_inference(
            state, frame_idx, reverse=False
        )

        suppressed = raw_out.get("suppressed_obj_ids", set()) or set()
        removed = raw_out.get("removed_obj_ids", set()) or set()
        return self.model._postprocess_output(
            state, raw_out, removed_obj_ids=removed, suppressed_obj_ids=suppressed
        )

    # ------------------------------------------------------------------
    # Business logic: spawn zones, end zones, keep-alive
    # ------------------------------------------------------------------

    def _apply_business_logic(self, raw: Dict[str, Any]) -> FrameResult:
        """
        Map raw SAM3 output to user-facing FrameResult applying zone and
        keep-alive policies.
        """
        frame_idx = self._global_frame_idx
        result = FrameResult(frame_idx=frame_idx, raw=raw)

        out_obj_ids: np.ndarray = raw["out_obj_ids"]    # [N]
        out_probs: np.ndarray = raw["out_probs"]        # [N]
        out_boxes: np.ndarray = raw["out_boxes_xywh"]  # [N, 4]
        out_masks: np.ndarray = raw["out_binary_masks"] # [N, H, W]

        sam3_ids_this_frame: Dict[int, int] = {
            int(oid): i for i, oid in enumerate(out_obj_ids)
        }

        for obj_id, idx in sam3_ids_this_frame.items():
            if obj_id in self._rejected_obj_ids:
                continue

            score = float(out_probs[idx])
            mask = out_masks[idx]
            eroded_box = _erode_and_box(mask, self.mask_erosion_radius)
            box = eroded_box if eroded_box is not None else out_boxes[idx].astype(np.float32)
            is_active_detection = (score >= self.conf_threshold) and mask.any()
            is_new = obj_id not in self._tracks

            if is_new:
                # Spawn zone filter
                if self.spawn_zones and not _overlaps_any_zone(box, self.spawn_zones):
                    self._rejected_obj_ids.add(obj_id)
                    self._remove_from_sam3(obj_id)
                    logger.debug(
                        "frame %d: obj %d rejected — outside spawn zones", frame_idx, obj_id
                    )
                    continue

                self._tracks[obj_id] = TrackRecord(
                    obj_id=obj_id,
                    first_frame=frame_idx,
                    last_active_frame=frame_idx if is_active_detection else frame_idx - 1,
                    last_box_xywh=box,
                )
                status = "new"
            else:
                record = self._tracks[obj_id]

                # End zone check
                if self.end_zones and not record.finished and _overlaps_any_zone(
                    box, self.end_zones
                ):
                    record.finished = True
                    record.last_box_xywh = box
                    result.finished_this_frame.append(obj_id)
                    self._remove_from_sam3(obj_id)
                    logger.debug(
                        "frame %d: obj %d finished (entered end zone)", frame_idx, obj_id
                    )
                    continue

                if record.finished:
                    continue

                if is_active_detection:
                    record.last_active_frame = frame_idx
                record.last_box_xywh = box

                frames_since = frame_idx - record.last_active_frame
                status = "active" if frames_since == 0 else "coasting"

            record = self._tracks[obj_id]
            if record.finished:
                continue

            result.active_tracks.append({
                "obj_id": obj_id,
                "box_xywh": box,
                "score": score,
                "binary_mask": mask,
                "status": status,
            })

        # Keep-alive: drop tracks that SAM3 stopped reporting and exceeded window
        for obj_id, record in list(self._tracks.items()):
            if record.finished:
                continue
            if obj_id not in sam3_ids_this_frame and obj_id not in self._rejected_obj_ids:
                frames_missing = frame_idx - record.last_active_frame
                if frames_missing > self.max_keep_alive:
                    del self._tracks[obj_id]
                    self._remove_from_sam3(obj_id)
                    result.dropped_this_frame.append(obj_id)
                    logger.debug(
                        "frame %d: obj %d dropped (keep-alive expired after %d frames)",
                        frame_idx, obj_id, frames_missing,
                    )

        # Periodic cleanup: prune stale entries from the bookkeeping sets so
        # they don't grow without bound during long-running sessions.
        if frame_idx % 500 == 0:
            self._prune_stale_id_sets()

        return result

    def _normalize_zones_if_pixel_coords(self) -> None:
        """
        If zones were given in pixel coordinates (any value > 1), divide by the
        frame dimensions so they match the normalised [0, 1] box space that SAM3
        produces.  Called once on the first frame when the image size is known.
        """
        if self._frame_size is None:
            return
        W, H = self._frame_size

        def _normalize(zones: List[List[float]]) -> List[List[float]]:
            if not zones:
                return zones
            if any(v > 1.0 for zone in zones for v in zone):
                return [
                    [z[0] / W, z[1] / H, z[2] / W, z[3] / H]
                    for z in zones
                ]
            return zones

        self.spawn_zones = _normalize(self.spawn_zones)
        self.end_zones = _normalize(self.end_zones)
        self.model.spawn_zone_filter = self.spawn_zones or None

    def _prune_stale_id_sets(self) -> None:
        """
        Remove obj_ids from ``_rejected_obj_ids`` and ``_removed_from_sam3``
        that are no longer referenced anywhere:

        * not in ``_tracks`` (already expired or never kept), and
        * not in SAM3's live ``obj_ids_per_gpu`` list.

        These sets are populated monotonically and without this cleanup they
        grow for the entire lifetime of the stream.  Pruning has no functional
        effect because the sets are only consulted for ids that are currently
        active in SAM3 or in ``_tracks``.
        """
        if self._inference_state is None:
            return
        tm = self._inference_state.get("tracker_metadata")
        live_ids: set = set()
        if tm is not None:
            for ids in (tm.get("obj_ids_per_gpu") or []):
                live_ids.update(int(x) for x in ids)
        track_ids = set(self._tracks.keys())
        still_needed = live_ids | track_ids

        before_rejected = len(self._rejected_obj_ids)
        before_removed = len(self._removed_from_sam3)
        self._rejected_obj_ids &= still_needed
        self._removed_from_sam3 &= still_needed
        pruned = (before_rejected - len(self._rejected_obj_ids)) + (
            before_removed - len(self._removed_from_sam3)
        )
        if pruned:
            logger.debug(
                "frame %d: pruned %d stale id(s) from bookkeeping sets "
                "(rejected %d→%d, removed_from_sam3 %d→%d)",
                self._global_frame_idx,
                pruned,
                before_rejected, len(self._rejected_obj_ids),
                before_removed, len(self._removed_from_sam3),
            )

    def _remove_from_sam3(self, obj_id: int) -> None:
        """Ask SAM3 to stop tracking obj_id (idempotent)."""
        if obj_id in self._removed_from_sam3:
            return
        try:
            # Compact gpu_metadata BEFORE remove_object strips obj_id from
            # obj_ids_per_gpu.  model.remove_object() updates the CPU tracker
            # metadata (obj_ids_per_gpu, etc.) but leaves the position-indexed
            # gpu_metadata tensors (N_obj, trk_keep_alive, …) untouched.
            # On the next frame, _process_hotstart_gpu asserts N_obj == prev_N_obj;
            # that assertion fires if we removed an object between frame runs
            # without also compacting gpu_metadata.
            self._compact_gpu_metadata_for_removal(obj_id)
            self.model.remove_object(
                self._inference_state, obj_id, frame_idx=self._global_frame_idx
            )
            self._removed_from_sam3.add(obj_id)
        except Exception as exc:
            logger.debug("remove_object(%d) failed: %s", obj_id, exc)
            return

        # --- Post-removal: rescue broken SAM2 sub-states ----------------------
        # When the removed object was the only one with mask inputs on the sole
        # conditioning frame, clear_all_points_in_frame cascades into
        # _reset_tracking_results, wiping ALL mask inputs and frame outputs for
        # that sub-state.  If other objects remain in obj_ids (new_obj_ids > 0),
        # _tracker_remove_objects keeps the sub-state alive but
        # cond_frame_outputs is now empty → next propagate_in_video raises
        # "No points are provided; please add points first".
        # Fix: forcefully evict the orphaned objects from SAM3 metadata and the
        # SAM2 sub-state so it becomes empty and gets properly dropped.
        sam2_states_snapshot = list(
            (self._inference_state or {}).get("sam2_inference_states", [])
        )
        for sub in sam2_states_snapshot:
            if (
                len(sub.get("obj_ids", [])) > 0
                and len(sub.get("output_dict", {}).get("cond_frame_outputs", {})) == 0
            ):
                stranded_ids = list(sub.get("obj_ids", []))
                for stranded_id in stranded_ids:
                    if stranded_id in self._removed_from_sam3:
                        continue
                    logger.debug(
                        "Evicting stranded obj %d from broken SAM2 sub-state "
                        "(cond_frame_outputs cleared by _reset_tracking_results)",
                        stranded_id,
                    )
                    try:
                        self._compact_gpu_metadata_for_removal(stranded_id)
                        self.model.remove_object(
                            self._inference_state,
                            stranded_id,
                            frame_idx=self._global_frame_idx,
                        )
                        self._removed_from_sam3.add(stranded_id)
                    except Exception as exc2:
                        logger.debug(
                            "Failed to evict stranded obj %d: %s",
                            stranded_id,
                            exc2,
                        )

    def _compact_gpu_metadata_for_removal(self, obj_id: int) -> None:
        """
        Remove obj_id's row from the position-indexed gpu_metadata tensors.

        gpu_metadata tensors (N_obj, obj_first_frame, trk_keep_alive, etc.) are
        shaped (N_obj,) and indexed by object position, not obj_id.  When SAM3
        removes an object during a frame run it calls compact_gpu_metadata which
        slices these tensors.  When we remove between frame runs we must replicate
        that slice here — otherwise prev_N_obj is stale on the next frame.

        Must be called BEFORE model.remove_object() so obj_id is still findable
        in obj_ids_per_gpu.
        """
        if self._inference_state is None:
            return
        tm = self._inference_state.get("tracker_metadata")
        if tm is None:
            return
        gm = tm.get("gpu_metadata")
        if not gm or gm.get("N_obj", 0) == 0:
            return

        obj_ids_per_gpu = tm.get("obj_ids_per_gpu")
        if not obj_ids_per_gpu:
            return
        rank0_ids = obj_ids_per_gpu[0]  # numpy array of obj_ids on GPU 0
        positions = np.where(rank0_ids == obj_id)[0]
        if len(positions) == 0:
            # Already removed internally by SAM3 hotstart; gpu_metadata is
            # already consistent — nothing to do.
            return

        idx = int(positions[0])
        n = int(gm["N_obj"])

        # Find device from any tensor in gm
        device = next(
            (t.device for t in gm.values() if isinstance(t, torch.Tensor)),
            torch.device("cpu"),
        )
        keep = torch.tensor(
            [i for i in range(n) if i != idx], dtype=torch.long, device=device
        )

        for key in (
            "obj_first_frame",
            "consecutive_unmatch_count",
            "trk_keep_alive",
            "removed_mask",
            "last_occluded_tensor",
        ):
            t = gm.get(key)
            if isinstance(t, torch.Tensor) and t.ndim >= 1:
                gm[key] = t[keep]

        t = gm.get("overlap_pair_counts")
        if isinstance(t, torch.Tensor) and t.ndim == 2:
            gm["overlap_pair_counts"] = t[keep][:, keep]

        gm["N_obj"] = n - 1

    # ------------------------------------------------------------------
    # External detection injection
    # ------------------------------------------------------------------

    def _inject_external_detections(
        self,
        frame_idx: int,
        external_boxes: List[List[float]],
    ) -> List[int]:
        """
        Add externally detected objects to SAM3's tracking state.

        Must be called inside the torch.inference_mode + autocast context
        (i.e. from within push_frame) so that backbone features for
        ``frame_idx`` are still cached in ``find_inputs``.

        Each box is ``[x1, y1, x2, y2]`` normalised [0, 1].  Returns the
        list of assigned obj_ids in the same order as ``external_boxes``.
        """
        state = self._inference_state
        if state is None:
            return []
        tm = state.get("tracker_metadata")
        if not tm:
            return []

        assigned_ids: List[int] = []
        for box in external_boxes:
            obj_id = int(tm.get("max_obj_id", -1)) + 1

            # SAM2 box-corner encoding: top-left label=2, bottom-right label=3
            x1, y1, x2, y2 = box
            points = torch.tensor([[x1, y1], [x2, y2]], dtype=torch.float32)
            labels = torch.tensor([2, 3], dtype=torch.long)

            _, out = self.model.add_sam2_new_points(
                inference_state=state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
                clear_old_points=True,
                rel_coordinates=True,
                use_prev_mem_frame=False,
            )
            if out is None:
                logger.warning(
                    "inject_detection: could not add obj %d at frame %d "
                    "(max_num_objects reached?)",
                    obj_id,
                    frame_idx,
                )
                continue

            # Extend position-indexed gpu_metadata so the N_obj == prev_N_obj
            # assertion in _process_hotstart_gpu passes on the next frame.
            self._extend_gpu_metadata_for_new_object(frame_idx)

            # Register track record, bypassing spawn zone filter (user explicitly injected it).
            self._tracks[obj_id] = TrackRecord(
                obj_id=obj_id,
                first_frame=frame_idx,
                last_active_frame=frame_idx,
            )
            self._rejected_obj_ids.discard(obj_id)
            self._removed_from_sam3.discard(obj_id)

            logger.debug(
                "frame %d: injected external detection as obj %d (box=%s)",
                frame_idx,
                obj_id,
                box,
            )
            assigned_ids.append(obj_id)

        return assigned_ids

    def _extend_gpu_metadata_for_new_object(self, frame_idx: int) -> None:
        """
        Append one new object's initial values to the position-indexed gpu_metadata tensors.

        Mirrors the ``extend_gpu_metadata_for_new_objects`` block inside
        ``sam3_multiplex_base.py:run_tracker_update_planning_phase``, which
        normally handles objects detected by SAM3 itself.  When we inject an
        object via ``add_sam2_new_points`` between frames we must also extend
        gpu_metadata, otherwise the ``N_obj == prev_N_obj`` assertion in
        ``_process_hotstart_gpu`` fires on the next push_frame.
        """
        state = self._inference_state
        if state is None:
            return
        tm = state.get("tracker_metadata")
        if not tm:
            return
        gm = tm.get("gpu_metadata")
        if gm is None:
            return

        device = self.model.device
        NEVER_OCCLUDED = -1

        def _cat(key, new_vals):
            existing = gm.get(key, torch.empty(0, dtype=new_vals.dtype, device=device))
            gm[key] = torch.cat([existing, new_vals])

        _cat("obj_first_frame", torch.full((1,), frame_idx, dtype=torch.long, device=device))
        _cat("consecutive_unmatch_count", torch.zeros(1, dtype=torch.long, device=device))
        _cat(
            "trk_keep_alive",
            torch.full((1,), self.model.init_trk_keep_alive, dtype=torch.long, device=device),
        )
        _cat("removed_mask", torch.zeros(1, dtype=torch.bool, device=device))
        _cat(
            "last_occluded_tensor",
            torch.full((1,), NEVER_OCCLUDED, dtype=torch.long, device=device),
        )

        # Grow the N×N overlap matrix by one row and column (new object has no
        # overlap history with anyone yet).
        old_N = gm.get("N_obj", 0)
        new_N = old_N + 1
        old_overlap = gm.get(
            "overlap_pair_counts",
            torch.zeros((0, 0), dtype=torch.long, device=device),
        )
        new_overlap = torch.zeros((new_N, new_N), dtype=torch.long, device=device)
        if old_N > 0:
            new_overlap[:old_N, :old_N] = old_overlap
        gm["overlap_pair_counts"] = new_overlap
        gm["N_obj"] = new_N

    # ------------------------------------------------------------------
    # Memory management
    # ------------------------------------------------------------------

    def _evict_old_frame_features(self) -> None:
        """
        Remove per-frame backbone feature cache entries for processed frames.

        Keeps GPU memory roughly constant for long streams by:
        - Evicting grounding_cache / multigpu_buffer entries older than the current frame.
        - Nulling out the processed FindStage in find_inputs (its tensors are no
          longer needed once the frame has been run through the backbone).

        Text features and tracker states are preserved.
        img_batch.tensors is already kept at 1 frame via _expand_inference_state.
        """
        state = self._inference_state
        if state is None:
            return

        # Evict per-frame sub-caches (grounding_cache, multigpu_buffer, etc.)
        fc = state["feature_cache"]
        keep_keys = {"text", "tracking_bounds"}
        for key in list(fc.keys()):
            if key in keep_keys:
                continue
            cache = fc[key]
            if not isinstance(cache, dict):
                continue
            old_keys = [
                k for k in cache
                if isinstance(k, int) and k < self._global_frame_idx
            ]
            for k in old_keys:
                del cache[k]

        # Release FindStage tensors for the frame we just finished — it will never
        # be re-run, and its img_ids=[0] reference is no longer meaningful.
        # cur = _global_frame_idx has already been incremented, so the frame we
        # just ran is cur-1, not cur (which would be the next frame's slot).
        find_inputs = state["input_batch"].find_inputs
        cur = self._global_frame_idx
        prev = cur - 1
        if 0 <= prev < len(find_inputs):
            find_inputs[prev] = None

        # Evict cached_frame_outputs for old frames — these hold GPU mask tensors
        # ({obj_id: mask_tensor}) for every frame and are the largest streaming leak.
        cfo = state.get("cached_frame_outputs")
        if cfo is not None:
            for k in [k for k in cfo if isinstance(k, int) and k < cur]:
                del cfo[k]

        # Evict per-frame tracker metadata dicts (CPU but unbounded)
        tm = state.get("tracker_metadata")
        if tm is not None:
            score_fw = tm.get("obj_id_to_sam2_score_frame_wise")
            if score_fw is not None:
                for k in [k for k in score_fw if isinstance(k, int) and k < cur]:
                    del score_fw[k]
            r0 = tm.get("rank0_metadata", {})
            sup = r0.get("suppressed_obj_ids")
            if sup is not None:
                for k in [k for k in sup if isinstance(k, int) and k < cur]:
                    del sup[k]

        # Evict old SAM2 tracking memory (maskmem_features / maskmem_pos_enc tensors).
        # The tracker only reads the last num_maskmem frames from non_cond_frame_outputs;
        # anything older is dead weight on GPU memory.
        tracker = getattr(self.model, "tracker", None)
        num_maskmem = getattr(tracker, "num_maskmem", 7)
        r = getattr(tracker, "memory_temporal_stride_for_eval", 1)
        evict_before = max(0, cur - num_maskmem * r - 2)  # 2-frame safety margin
        if evict_before > 0:
            for sub_state in state.get("sam2_inference_states", []):
                # consolidated output_dict
                ncfo = sub_state.get("output_dict", {}).get("non_cond_frame_outputs", {})
                for k in [k for k in ncfo if isinstance(k, int) and k < evict_before]:
                    del ncfo[k]
                # per-object output_dict_per_obj
                for obj_dict in sub_state.get("output_dict_per_obj", {}).values():
                    ncfo2 = obj_dict.get("non_cond_frame_outputs", {})
                    for k in [k for k in ncfo2 if isinstance(k, int) and k < evict_before]:
                        del ncfo2[k]

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    _debug_prev_alloc_gb: float = 0.0

    def debug_memory(self) -> None:
        """
        Print a snapshot of key data-structure sizes to help diagnose leaks.

        Call every N frames, e.g.::

            if frame_idx % 50 == 0:
                tracker.debug_memory()
        """
        state = self._inference_state
        if state is None:
            print("[debug_memory] no inference state")
            return

        frame = self._global_frame_idx
        print(f"\n=== debug_memory  frame={frame} ===")

        # -- Application-level track state --------------------------------
        active_ids = [oid for oid, r in self._tracks.items() if not r.finished]
        coasting_ids = [
            oid for oid in active_ids
            if frame - self._tracks[oid].last_active_frame > 0
        ]
        sam2_total = sum(
            len(s.get("output_dict_per_obj", {}))
            for s in (state.get("sam2_inference_states") or [])
        )
        print(
            f"tracks: total={len(self._tracks)}  active_in_sam2={sam2_total}"
            f"  coasting={len(coasting_ids)} ids={coasting_ids}"
        )

        # -- GPU ---------------------------------------------------------
        alloc_gb = torch.cuda.memory_allocated() / 1e9
        res_gb = torch.cuda.memory_reserved() / 1e9
        delta_mb = (alloc_gb - self._debug_prev_alloc_gb) * 1e3
        self._debug_prev_alloc_gb = alloc_gb
        print(
            f"GPU  allocated={alloc_gb:.3f} GB  reserved={res_gb:.3f} GB"
            f"  delta={delta_mb:+.1f} MB since last call"
        )

        # -- per-frame lists (CPU, grow forever — None entries only) -----
        ib = state["input_batch"]
        non_none_find = sum(1 for x in ib.find_inputs if x is not None)
        print(
            f"per-frame lists:  find_inputs={len(ib.find_inputs)} ({non_none_find} non-None)"
            f"  previous_stages_out={len(state['previous_stages_out'])}"
            f"  per_frame_geometric_prompt={len(state['per_frame_geometric_prompt'])}"
        )

        # -- feature_cache -----------------------------------------------
        fc = state["feature_cache"]
        for k, v in fc.items():
            if isinstance(v, dict):
                int_keys = [x for x in v if isinstance(x, int)]
                print(
                    f"feature_cache[{k!r}]:  {len(v)} entries"
                    + (f"  int_keys={sorted(int_keys)[:8]}" if int_keys else "")
                )
            else:
                print(f"feature_cache[{k!r}]:  (non-dict, type={type(v).__name__})")

        # -- cached_frame_outputs ----------------------------------------
        cfo = state.get("cached_frame_outputs") or {}
        print(f"cached_frame_outputs:  {len(cfo)} entries  keys={sorted(cfo.keys())[:8]}")

        # -- tracker_metadata --------------------------------------------
        tm = state.get("tracker_metadata") or {}
        sfw = tm.get("obj_id_to_sam2_score_frame_wise") or {}
        sup = (tm.get("rank0_metadata") or {}).get("suppressed_obj_ids") or {}
        print(f"tracker_metadata:  score_frame_wise={len(sfw)}  suppressed={len(sup)}")

        # -- SAM2 sub-states ---------------------------------------------
        for i, sub in enumerate(state.get("sam2_inference_states", [])):
            od = sub.get("output_dict", {})
            cond = od.get("cond_frame_outputs", {})
            ncond = od.get("non_cond_frame_outputs", {})
            per_obj = sub.get("output_dict_per_obj", {})
            obj_nc_counts = {
                oid: len((d.get("non_cond_frame_outputs") or {}))
                for oid, d in per_obj.items()
            }
            # consolidated_frame_inds tracks which frames have been processed;
            # these sets grow indefinitely with frame count (CPU only, ints only)
            cfi = sub.get("consolidated_frame_inds", {})
            cfi_sizes = {k: len(v) for k, v in cfi.items() if isinstance(v, (set, dict))}
            print(
                f"sam2_state[{i}]:  cond={len(cond)}  non_cond={len(ncond)}"
                f"  per_obj={obj_nc_counts}"
                f"  consolidated_frame_inds={cfi_sizes}"
            )

        # -- top GPU tensors by size (gc walk, slow but thorough) --------
        import gc
        tensors: List[Tuple[int, Any, Any]] = []
        for i, obj in enumerate(gc.get_objects()):
            try:
                if torch.is_tensor(obj) and obj.is_cuda:
                    tensors.append((obj.element_size() * obj.nelement(), tuple(obj.shape), i, obj.dtype))
            except Exception:
                pass
        tensors.sort(reverse=True)
        print(f"Top 10 live GPU tensors ({len(tensors)} total):")
        for sz, shape, _, dtype in tensors[:10]:
            print(f"  {sz/1e6:8.2f} MB  {shape}  {dtype}")
        print()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    @property
    def active_track_ids(self) -> List[int]:
        """Currently active (non-finished) track IDs."""
        return [oid for oid, r in self._tracks.items() if not r.finished]

    @property
    def frame_count(self) -> int:
        """Number of frames processed so far."""
        return self._global_frame_idx
