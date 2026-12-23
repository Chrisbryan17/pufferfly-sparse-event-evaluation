"""Source-derived, sparse ORN branch-release event overlays.

The overlay is additive to the canonical integer synapse-count graph. It is
kept separate so the PFB bytes and all non-selected edges remain unchanged.
Production construction should use :func:`build_orn_branch_release_overlay_from_files`
so both source-file hashes are verified before the overlay can be used.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Mapping

import numpy as np

from pufferfly.artifact import GraphArtifact, GraphArrays
from pufferfly.roles import Role


_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_BRANCH_RELATIONS = (
    "ipsilateral",
    "contralateral",
    "unknown_or_midline",
)
_RELEASE_SCOPE = "AL_ipsilateral_only"


def sha256_file(path: str | Path) -> str:
    """Hash a file without reading the complete artifact into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(64 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def graph_arrays_sha256(arrays: GraphArrays) -> str:
    """Return a stable digest of the semantic graph arrays.

    This digest is distinct from the raw PFB file hash. It binds an overlay to
    the exact canonical arrays passed to the CPU backend, including role flags.
    """
    canonical = arrays.canonical()
    digest = hashlib.sha256(b"pufferfly-graph-arrays-v1\0")
    for name in (
        "neuron_ids",
        "row_ptr",
        "post",
        "weight",
        "nt_sign",
        "role_flags",
    ):
        values = getattr(canonical, name)
        digest.update(name.encode("ascii") + b"\0")
        digest.update(len(values).to_bytes(8, "little", signed=False))
        digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def _check_sha256(value: str, field: str) -> None:
    if not isinstance(value, str) or not _SHA256_RE.fullmatch(value):
        raise ValueError(f"{field} must be a lowercase SHA-256 hex digest")


def _strict_int(value: object, field: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{field} must be an integer")
    return int(value)


@dataclass(frozen=True)
class OrnBranchReleaseOverlay:
    """Per-edge branch counts and their sparse fractional event increments."""

    pre_indices: np.ndarray
    edge_indices: np.ndarray
    al_ipsilateral_counts: np.ndarray
    al_contralateral_counts: np.ndarray
    al_unknown_counts: np.ndarray
    non_al_counts: np.ndarray
    added_weights: np.ndarray
    release_factor: float
    graph_sha256: str
    graph_arrays_sha256: str
    branch_report_sha256: str
    selected_pair_count: int
    reconciled_pair_count: int

    def validate(self, arrays: GraphArrays) -> None:
        arrays.validate()
        _check_sha256(self.graph_sha256, "graph_sha256")
        _check_sha256(self.graph_arrays_sha256, "graph_arrays_sha256")
        _check_sha256(self.branch_report_sha256, "branch_report_sha256")
        if graph_arrays_sha256(arrays) != self.graph_arrays_sha256:
            raise ValueError("overlay is bound to different canonical graph arrays")

        pre = np.asarray(self.pre_indices)
        edges = np.asarray(self.edge_indices)
        count_arrays = tuple(
            np.asarray(values)
            for values in (
                self.al_ipsilateral_counts,
                self.al_contralateral_counts,
                self.al_unknown_counts,
                self.non_al_counts,
            )
        )
        added = np.asarray(self.added_weights, dtype=np.float64)
        if not np.issubdtype(pre.dtype, np.integer) or not np.issubdtype(
            edges.dtype, np.integer
        ):
            raise ValueError("overlay graph indices must use integer arrays")
        if any(not np.issubdtype(values.dtype, np.integer) for values in count_arrays):
            raise ValueError("overlay branch counts must use integer arrays")
        if pre.ndim != 1 or edges.ndim != 1 or added.ndim != 1:
            raise ValueError("overlay indices and weights must be one-dimensional")
        if any(values.ndim != 1 for values in count_arrays):
            raise ValueError("overlay branch counts must be one-dimensional")
        if not all(
            len(values) == len(edges)
            for values in (pre, added, *count_arrays)
        ):
            raise ValueError("overlay arrays must have identical lengths")
        pre64 = pre.astype(np.int64, copy=False)
        edges64 = edges.astype(np.int64, copy=False)
        if len(edges) and (
            np.any(pre64 < 0)
            or np.any(pre64 >= arrays.n)
            or np.any(edges64 < 0)
            or np.any(edges64 >= arrays.e)
        ):
            raise ValueError("overlay contains an out-of-range graph index")
        if len(edges) and len(np.unique(edges64)) != len(edges):
            raise ValueError("overlay edge indices must be unique")
        if not np.isfinite(added).all() or np.any(added < 0):
            raise ValueError("overlay weights must be finite and nonnegative")
        if not math.isfinite(self.release_factor) or self.release_factor < 1.0:
            raise ValueError("release_factor must be finite and at least 1.0")
        if (
            isinstance(self.selected_pair_count, bool)
            or not isinstance(self.selected_pair_count, int)
            or isinstance(self.reconciled_pair_count, bool)
            or not isinstance(self.reconciled_pair_count, int)
            or self.selected_pair_count != len(edges)
            or self.reconciled_pair_count != self.selected_pair_count
        ):
            raise ValueError("every selected body pair must be present and reconciled")

        row_ptr = np.asarray(arrays.row_ptr, dtype=np.int64)
        edge_owner = np.searchsorted(row_ptr[1:], edges64, side="right")
        if not np.array_equal(edge_owner, pre64):
            raise ValueError("overlay edge does not belong to its declared presynaptic neuron")
        role_flags = np.asarray(arrays.role_flags, dtype=np.uint32)[pre64]
        left_bit = int(Role.ATTRACT_LEFT)
        right_bit = int(Role.ATTRACT_RIGHT)
        left = (role_flags & left_bit) != 0
        right = (role_flags & right_bit) != 0
        if len(pre) and np.any(left == right):
            raise ValueError("overlay source must have exactly one attractant-side role")

        counts64 = [values.astype(np.uint64, copy=False) for values in count_arrays]
        if any(np.any(values < 0) for values in count_arrays):
            raise ValueError("overlay branch counts must be nonnegative")
        branch_totals = counts64[0] + counts64[1] + counts64[2] + counts64[3]
        graph_weights = np.asarray(arrays.weight, dtype=np.uint64)[edges64]
        if not np.array_equal(branch_totals, graph_weights):
            raise ValueError("AL and non-AL counts do not reconcile to graph weights")
        expected_added = (float(self.release_factor) - 1.0) * counts64[0].astype(
            np.float64
        )
        if not np.allclose(added, expected_added, rtol=1e-12, atol=1e-12):
            raise ValueError("overlay increments do not match q times AL ipsilateral counts")


def build_orn_branch_release_overlay(
    graph: GraphArrays | GraphArtifact,
    branch_report: Mapping[str, object],
    *,
    graph_sha256: str,
    branch_report_sha256: str,
    release_factor: float = 1.40,
) -> OrnBranchReleaseOverlay:
    """Build q-only event increments from audited per-body-pair counts.

    The graph's integer weights remain intact. For every outgoing edge of each
    attractant-role ORN, the returned increment is
    ``(release_factor - 1) * n_AL_ipsilateral``. Synapses outside the antennal
    lobe (AL) are preserved at their original weight; regular graph propagation
    supplies the complete integer synapse-count weight. Source metadata and
    complete selected-edge coverage are checked before construction.

    Callers holding source files should prefer
    :func:`build_orn_branch_release_overlay_from_files`, which computes both
    raw-file hashes instead of accepting caller-provided hash strings.
    """
    _check_sha256(graph_sha256, "graph_sha256")
    _check_sha256(branch_report_sha256, "branch_report_sha256")
    if not math.isfinite(release_factor) or release_factor < 1.0:
        raise ValueError("release_factor must be finite and at least 1.0")
    if isinstance(graph, GraphArtifact):
        if sha256_file(graph.path) != graph_sha256:
            raise ValueError("PFB bytes do not match the requested graph hash")
        arrays = graph.arrays(copy=False)
    else:
        arrays = graph.canonical()
    arrays.validate()

    graph_meta = branch_report.get("graph")
    if not isinstance(graph_meta, Mapping):
        raise ValueError("branch report must contain graph identity metadata")
    if graph_meta.get("sha256") != graph_sha256:
        raise ValueError("branch report graph hash does not match the requested graph")
    if _strict_int(graph_meta.get("neurons"), "graph.neurons") != arrays.n:
        raise ValueError("branch report neuron count does not match canonical graph")
    if _strict_int(graph_meta.get("body_pair_edges"), "graph.body_pair_edges") != arrays.e:
        raise ValueError("branch report edge count does not match canonical graph")

    selection = branch_report.get("selection")
    if not isinstance(selection, Mapping):
        raise ValueError("branch report must contain selection metadata")
    rows = branch_report.get("per_graph_pair")
    if not isinstance(rows, list) or not rows:
        raise ValueError("branch report must contain nonempty per_graph_pair rows")

    roles = np.asarray(arrays.role_flags, dtype=np.uint32)
    left = (roles & int(Role.ATTRACT_LEFT)) != 0
    right = (roles & int(Role.ATTRACT_RIGHT)) != 0
    if np.any(left & right):
        raise ValueError("an odor-role source has both attractant-side bits")
    source_indices = np.flatnonzero(left | right)
    side_counts = {
        "left": int(np.count_nonzero(left)),
        "right": int(np.count_nonzero(right)),
    }
    if _strict_int(selection.get("selected_neurons"), "selection.selected_neurons") != len(
        source_indices
    ):
        raise ValueError("branch report selected-neuron count does not match graph roles")
    reported_side_counts = selection.get("side_counts")
    if not isinstance(reported_side_counts, Mapping):
        raise ValueError("branch report must contain selected side counts")
    if {
        side: _strict_int(reported_side_counts.get(side), f"selection.side_counts.{side}")
        for side in ("left", "right")
    } != side_counts:
        raise ValueError("branch report side counts do not match graph roles")

    id_to_index = {int(body_id): i for i, body_id in enumerate(arrays.neuron_ids)}
    row_ptr = np.asarray(arrays.row_ptr, dtype=np.int64)
    post = np.asarray(arrays.post)
    weight = np.asarray(arrays.weight)
    expected_edge_count = int(
        np.sum(row_ptr[source_indices + 1] - row_ptr[source_indices], dtype=np.int64)
    )
    reported_pairs: set[tuple[int, int]] = set()
    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("branch report per_graph_pair rows must be mappings")
        try:
            pair_key = (
                _strict_int(row["body_pre"], "body_pre"),
                _strict_int(row["body_post"], "body_post"),
            )
        except KeyError as exc:
            raise ValueError("branch report pair is missing required body IDs") from exc
        if pair_key in reported_pairs:
            raise ValueError("branch report contains a duplicate body pair")
        reported_pairs.add(pair_key)
    if len(rows) != expected_edge_count:
        raise ValueError(
            "branch report does not cover every outgoing edge of the selected ORNs"
        )

    pre_indices: list[int] = []
    edge_indices: list[int] = []
    al_ipsilateral_counts: list[int] = []
    al_contralateral_counts: list[int] = []
    al_unknown_counts: list[int] = []
    non_al_counts: list[int] = []
    added_weights: list[float] = []
    seen_edges: set[int] = set()
    reconciled = 0

    for row in rows:
        if not isinstance(row, Mapping):
            raise ValueError("branch report per_graph_pair rows must be mappings")
        try:
            pre_body = _strict_int(row["body_pre"], "body_pre")
            post_body = _strict_int(row["body_post"], "body_post")
            expected_weight = _strict_int(row["graph_weight"], "graph_weight")
            relation_counts = row["branch_relation_counts"]
            al_relation_counts = row["AL_branch_relation_counts"]
            partner_rows = _strict_int(row["partner_rows"], "partner_rows")
            al_partner_rows = _strict_int(row["AL_partner_rows"], "AL_partner_rows")
        except KeyError as exc:
            raise ValueError("branch report pair is missing required fields") from exc
        if not isinstance(relation_counts, Mapping):
            raise ValueError("branch_relation_counts must be a mapping")
        if not isinstance(al_relation_counts, Mapping):
            raise ValueError("AL_branch_relation_counts must be a mapping")
        if set(relation_counts) - set(_BRANCH_RELATIONS):
            raise ValueError("branch_relation_counts contains an unknown relation")
        if set(al_relation_counts) - set(_BRANCH_RELATIONS):
            raise ValueError("AL_branch_relation_counts contains an unknown relation")
        try:
            counts = tuple(
                _strict_int(
                    relation_counts.get(relation, 0),
                    f"branch_relation_counts.{relation}",
                )
                for relation in _BRANCH_RELATIONS
            )
            al_counts = tuple(
                _strict_int(
                    al_relation_counts.get(relation, 0),
                    f"AL_branch_relation_counts.{relation}",
                )
                for relation in _BRANCH_RELATIONS
            )
        except KeyError as exc:
            raise ValueError("branch report pair has an invalid relation count") from exc

        try:
            pre_index = id_to_index[pre_body]
            post_index = id_to_index[post_body]
        except KeyError as exc:
            raise ValueError(f"branch report references body absent from graph: {exc.args[0]}") from exc
        source_role = int(roles[pre_index])
        source_left = bool(source_role & int(Role.ATTRACT_LEFT))
        source_right = bool(source_role & int(Role.ATTRACT_RIGHT))
        if source_left == source_right:
            raise ValueError("selected ORN source must have exactly one attractant-side role")
        if (
            any(count < 0 for count in (*counts, *al_counts))
            or sum(counts) != expected_weight
            or partner_rows != expected_weight
            or sum(al_counts) != al_partner_rows
            or any(al_count > count for al_count, count in zip(al_counts, counts, strict=True))
        ):
            raise ValueError(
                "all-graph and AL branch counts must be nonnegative and reconcile "
                "to their partner and graph weights"
            )

        start, stop = int(row_ptr[pre_index]), int(row_ptr[pre_index + 1])
        matches = np.flatnonzero(post[start:stop] == post_index)
        if len(matches) != 1:
            raise ValueError("selected body pair must map to exactly one canonical graph edge")
        edge_index = start + int(matches[0])
        if edge_index in seen_edges:
            raise ValueError("branch report contains a duplicate canonical graph edge")
        if int(weight[edge_index]) != expected_weight:
            raise ValueError("branch report graph weight does not match canonical PFB edge")
        seen_edges.add(edge_index)
        pre_indices.append(pre_index)
        edge_indices.append(edge_index)
        al_ipsilateral_counts.append(al_counts[0])
        al_contralateral_counts.append(al_counts[1])
        al_unknown_counts.append(al_counts[2])
        non_al_counts.append(expected_weight - sum(al_counts))
        added_weights.append((release_factor - 1.0) * al_counts[0])
        reconciled += 1

    expected_edges = {
        edge
        for source in source_indices
        for edge in range(int(row_ptr[source]), int(row_ptr[source + 1]))
    }
    if seen_edges != expected_edges:
        raise ValueError("branch report selected-edge set differs from graph-role edges")

    order = np.argsort(edge_indices, kind="stable")
    overlay = OrnBranchReleaseOverlay(
        pre_indices=np.asarray(pre_indices, dtype=np.int32)[order],
        edge_indices=np.asarray(edge_indices, dtype=np.int64)[order],
        al_ipsilateral_counts=np.asarray(al_ipsilateral_counts, dtype=np.uint32)[order],
        al_contralateral_counts=np.asarray(al_contralateral_counts, dtype=np.uint32)[order],
        al_unknown_counts=np.asarray(al_unknown_counts, dtype=np.uint32)[order],
        non_al_counts=np.asarray(non_al_counts, dtype=np.uint32)[order],
        added_weights=np.asarray(added_weights, dtype=np.float64)[order],
        release_factor=float(release_factor),
        graph_sha256=graph_sha256,
        graph_arrays_sha256=graph_arrays_sha256(arrays),
        branch_report_sha256=branch_report_sha256,
        selected_pair_count=len(rows),
        reconciled_pair_count=reconciled,
    )
    overlay.validate(arrays)
    return overlay


def build_orn_branch_release_overlay_from_files(
    graph_path: str | Path,
    branch_report_path: str | Path,
    *,
    release_factor: float = 1.40,
) -> OrnBranchReleaseOverlay:
    """Load a PFB and branch audit, verifying both exact source-file hashes."""
    graph_path = Path(graph_path)
    branch_report_path = Path(branch_report_path)
    graph_hash = sha256_file(graph_path)
    report_bytes = branch_report_path.read_bytes()
    report_hash = hashlib.sha256(report_bytes).hexdigest()
    try:
        branch_report = json.loads(report_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("branch report is not valid UTF-8 JSON") from exc
    if not isinstance(branch_report, Mapping):
        raise ValueError("branch report root must be a JSON object")

    artifact = GraphArtifact.open(graph_path)
    return build_orn_branch_release_overlay(
        artifact.arrays(copy=False),
        branch_report,
        graph_sha256=graph_hash,
        branch_report_sha256=report_hash,
        release_factor=release_factor,
    )


def _overlay_payload(overlay: OrnBranchReleaseOverlay) -> dict[str, object]:
    return {
        "format": "pufferfly-orn-branch-release-overlay-v3",
        "release_scope": _RELEASE_SCOPE,
        "release_factor": float(overlay.release_factor),
        "graph_sha256": overlay.graph_sha256,
        "graph_arrays_sha256": overlay.graph_arrays_sha256,
        "branch_report_sha256": overlay.branch_report_sha256,
        "selected_pair_count": int(overlay.selected_pair_count),
        "reconciled_pair_count": int(overlay.reconciled_pair_count),
        "edges": [
            {
                "pre_index": int(pre),
                "edge_index": int(edge),
                "al_ipsilateral": int(ipsi),
                "al_contralateral": int(contra),
                "al_unknown_or_midline": int(unknown),
                "non_al": int(non_al),
                "added_weight": float(added),
            }
            for pre, edge, ipsi, contra, unknown, non_al, added in zip(
                overlay.pre_indices,
                overlay.edge_indices,
                overlay.al_ipsilateral_counts,
                overlay.al_contralateral_counts,
                overlay.al_unknown_counts,
                overlay.non_al_counts,
                overlay.added_weights,
                strict=True,
            )
        ],
    }


def _canonical_json_bytes(value: Mapping[str, object]) -> bytes:
    return (
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
        + b"\n"
    )


def write_orn_branch_release_sidecar(
    overlay: OrnBranchReleaseOverlay,
    graph: GraphArrays | GraphArtifact,
    sidecar_path: str | Path,
) -> tuple[Path, Path]:
    """Write a deterministic JSON sidecar and its SHA-256 manifest, no clobber."""
    if isinstance(graph, GraphArtifact) and sha256_file(graph.path) != overlay.graph_sha256:
        raise ValueError("PFB bytes do not match the overlay graph hash")
    arrays = graph.arrays(copy=False) if isinstance(graph, GraphArtifact) else graph
    overlay.validate(arrays)
    sidecar_path = Path(sidecar_path)
    manifest_path = sidecar_path.with_name(sidecar_path.name + ".manifest.json")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    payload_bytes = _canonical_json_bytes(_overlay_payload(overlay))
    manifest = {
        "format": "pufferfly-orn-branch-release-manifest-v3",
        "release_scope": _RELEASE_SCOPE,
        "sidecar_file": sidecar_path.name,
        "sidecar_sha256": hashlib.sha256(payload_bytes).hexdigest(),
        "graph_sha256": overlay.graph_sha256,
        "graph_arrays_sha256": overlay.graph_arrays_sha256,
        "branch_report_sha256": overlay.branch_report_sha256,
        "release_factor": float(overlay.release_factor),
        "selected_pair_count": int(overlay.selected_pair_count),
        "reconciled_pair_count": int(overlay.reconciled_pair_count),
    }
    manifest_bytes = _canonical_json_bytes(manifest)

    sidecar_created = False
    try:
        with sidecar_path.open("xb") as stream:
            stream.write(payload_bytes)
        sidecar_created = True
        with manifest_path.open("xb") as stream:
            stream.write(manifest_bytes)
    except BaseException:
        if sidecar_created:
            sidecar_path.unlink(missing_ok=True)
        raise
    return sidecar_path, manifest_path


def load_orn_branch_release_sidecar(
    sidecar_path: str | Path,
    graph_path: str | Path,
    branch_report_path: str | Path,
    *,
    release_factor: float = 1.40,
) -> OrnBranchReleaseOverlay:
    """Verify sidecar bytes against manifest and rebuild from pinned source files.

    Rebuilding and byte-comparing the deterministic payload prevents a
    self-consistent but source-inconsistent sidecar/manifest pair from being
    accepted. Both raw source files and the exact graph arrays are revalidated.
    """
    sidecar_path = Path(sidecar_path)
    manifest_path = sidecar_path.with_name(sidecar_path.name + ".manifest.json")
    try:
        payload_bytes = sidecar_path.read_bytes()
        manifest = json.loads(manifest_path.read_bytes())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("sidecar or manifest is missing or invalid JSON") from exc
    if not isinstance(manifest, Mapping):
        raise ValueError("sidecar manifest root must be a JSON object")
    if manifest.get("format") != "pufferfly-orn-branch-release-manifest-v3":
        raise ValueError("unsupported branch-release sidecar manifest")
    if manifest.get("release_scope") != _RELEASE_SCOPE:
        raise ValueError("branch-release sidecar is not scoped to AL ipsilateral counts")
    if manifest.get("sidecar_file") != sidecar_path.name:
        raise ValueError("sidecar manifest names a different payload file")
    actual_sidecar_hash = hashlib.sha256(payload_bytes).hexdigest()
    if manifest.get("sidecar_sha256") != actual_sidecar_hash:
        raise ValueError("branch-release sidecar hash does not match its manifest")

    expected = build_orn_branch_release_overlay_from_files(
        graph_path,
        branch_report_path,
        release_factor=release_factor,
    )
    expected_payload = _canonical_json_bytes(_overlay_payload(expected))
    if payload_bytes != expected_payload:
        raise ValueError("branch-release sidecar does not match pinned source files")
    expected_manifest = {
        "format": "pufferfly-orn-branch-release-manifest-v3",
        "release_scope": _RELEASE_SCOPE,
        "sidecar_file": sidecar_path.name,
        "sidecar_sha256": hashlib.sha256(expected_payload).hexdigest(),
        "graph_sha256": expected.graph_sha256,
        "graph_arrays_sha256": expected.graph_arrays_sha256,
        "branch_report_sha256": expected.branch_report_sha256,
        "release_factor": float(expected.release_factor),
        "selected_pair_count": int(expected.selected_pair_count),
        "reconciled_pair_count": int(expected.reconciled_pair_count),
    }
    if manifest != expected_manifest:
        raise ValueError("branch-release sidecar manifest does not match pinned sources")
    return expected
