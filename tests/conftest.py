"""Shared offline mock transport fixtures for Waiter Cookbook tests.

When ``weightlabs-waiter`` is installed, fixtures construct a real
``WaiterClient`` wired to ``httpx.MockTransport`` so every SDK call, HTTP path,
and JSON payload is exercised end-to-end. In clean environments where
``weightlabs-waiter`` is not installed yet, a signature-compatible mock client
exercises the same transport routes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest


@dataclass
class MockWaiterState:
    """In-memory state backing the mock Waiter REST API."""

    next_branch_num: int = 1
    next_commit_num: int = 1
    branches: dict[str, dict[str, Any]] = field(default_factory=dict)
    requests: list[tuple[str, str]] = field(default_factory=list)
    kl_override: float | None = None
    reverted_branches: list[str] = field(default_factory=list)

    def make_branch(self, model_id: str, name: str | None = None, parent_id: str | None = None) -> dict[str, Any]:
        bid = f"br_mock_{self.next_branch_num}"
        self.next_branch_num += 1
        cid = f"cm_init_{self.next_commit_num}"
        self.next_commit_num += 1
        info = {
            "branch_id": bid,
            "model_id": model_id,
            "name": name or bid,
            "parent_branch_id": parent_id,
            "head_commit_id": cid,
            "commits": [cid],
        }
        self.branches[bid] = info
        return info

    def add_commit(self, bid: str, message: str = "edit") -> str:
        cid = f"cm_{self.next_commit_num}"
        self.next_commit_num += 1
        self.branches[bid]["head_commit_id"] = cid
        self.branches[bid]["commits"].append(cid)
        return cid


def build_mock_transport(state: MockWaiterState) -> httpx.MockTransport:
    """Return an ``httpx.MockTransport`` handling Waiter Core REST routes."""

    def handler(request: httpx.Request) -> httpx.Response:
        method = request.method
        path = request.url.path
        state.requests.append((method, path))
        body: dict[str, Any] = {}
        if request.content:
            try:
                body = json.loads(request.content.decode("utf-8"))
            except Exception:
                body = {}

        if method == "POST" and path == "/v1/models/load":
            return httpx.Response(200, json={"status": "ready", "model_id": body.get("model_id")})

        if method == "GET" and path == "/v1/model_ops/svd":
            return httpx.Response(
                200,
                json={
                    "param": request.url.params.get("param"),
                    "singular_values": [12.4, 8.1, 5.3, 3.9],
                    "u_top": [[0.25, -0.15, 0.4, 0.1]],
                },
            )

        if method == "POST" and path == "/v1/model_ops/gram":
            return httpx.Response(
                200,
                json={"layer": body.get("layer", 0), "eigenvalues": [42.0, 19.5, 9.2, 4.1]},
            )

        if method == "POST" and path == "/v1/model_ops/project_vocab":
            return httpx.Response(
                200,
                json={
                    "tokens": [
                        {"token": " sorry", "score": 4.82},
                        {"token": " cannot", "score": 4.15},
                        {"token": " assist", "score": 3.74},
                    ]
                },
            )

        if method == "POST" and path == "/v1/branches":
            info = state.make_branch(body["model_id"], body.get("name"))
            return httpx.Response(200, json=info)

        if method == "POST" and path == "/v1/batch/score":
            items = body.get("items", [])
            results = [
                {"branch_id": item["branch_id"], "logprob": -0.42 + idx * 0.05}
                for idx, item in enumerate(items)
            ]
            return httpx.Response(200, json={"results": results})

        if path.startswith("/v1/branches/"):
            parts = path.strip("/").split("/")
            bid = parts[2]
            action = parts[3] if len(parts) > 3 else None

            if action is None and method == "GET":
                return httpx.Response(200, json=state.branches[bid])
            if action is None and method == "DELETE":
                state.branches.pop(bid, None)
                return httpx.Response(200, json={"deleted": bid})
            if action == "fork" and method == "POST":
                parent = state.branches[bid]
                info = state.make_branch(parent["model_id"], body.get("name"), parent_id=bid)
                return httpx.Response(200, json=info)
            if action == "patches" and method == "POST":
                cid = state.add_commit(bid, body.get("message", "patch"))
                return httpx.Response(200, json={"commit_id": cid, "num_patches": len(body.get("patches", []))})
            if action == "revert" and method == "POST":
                state.reverted_branches.append(bid)
                commits = state.branches[bid]["commits"]
                if len(commits) > 1:
                    commits.pop()
                    state.branches[bid]["head_commit_id"] = commits[-1]
                return httpx.Response(200, json={"reverted": True, "head_commit_id": commits[-1]})
            if action == "import_lora" and method == "POST":
                cid = state.add_commit(bid, body.get("message") or "import_lora")
                return httpx.Response(200, json={"commit_id": cid, "repo_id": body.get("repo_id")})
            if action == "diff" and method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "params": [
                            {
                                "param": "model.layers.15.mlp.down_proj.weight",
                                "singular_values": [5.2, 0.31, 0.14, 0.08],
                                "u_top": [[0.2, 0.3, -0.4, 0.1]],
                            }
                        ]
                    },
                )
            if action == "trace" and method == "POST":
                return httpx.Response(
                    200,
                    json={"layers": [{"layer": ly, "norm": 12.3} for ly in (body.get("layers") or [12, 16])]},
                )
            if action == "causal_scan" and method == "POST":
                gran = body.get("granularity", "layer")
                if gran == "head":
                    effects = [
                        {"layer": 16, "head": 3, "effect": 0.44},
                        {"layer": 16, "head": 7, "effect": 0.31},
                    ]
                else:
                    effects = [
                        {"layer": 16, "effect": 0.62},
                        {"layer": 15, "effect": 0.28},
                        {"layer": 12, "effect": 0.09},
                    ]
                return httpx.Response(200, json={"granularity": gran, "effects": effects})
            if action == "intervene" and method == "POST":
                return httpx.Response(
                    200,
                    json={"inputs": body.get("inputs", []), "top_tokens": [[" Rome", -0.21]]},
                )
            if action == "grad_probe" and method == "POST":
                return httpx.Response(
                    200,
                    json={
                        "params": [
                            {"param": p, "singular_values": [1.8, 0.7, 0.3]}
                            for p in body.get("target_params", [])
                        ]
                    },
                )
            if action == "sandbox_exec" and method == "POST":
                cid = state.add_commit(bid, body.get("commit_message", "sandbox_exec"))
                return httpx.Response(
                    200,
                    json={"committed_commit_id": cid, "result": {"tensors_modified": 1}},
                )
            if action == "eval_drift" and method == "POST":
                kl = state.kl_override if state.kl_override is not None else 0.012
                return httpx.Response(200, json={"kl_div": kl, "num_prompts": len(body.get("prompts") or [1, 2])})
            if action == "sample" and method == "POST":
                prompts = body.get("prompts", [])
                return httpx.Response(
                    200,
                    json={"completions": [f"{p} Rome." for p in prompts]},
                )
            if action == "logprobs" and method == "POST":
                items = body.get("items", [])
                return httpx.Response(
                    200,
                    json={
                        "results": [
                            {"prompt": it["prompt"], "logprob": -0.35, "base_logprob": -0.34}
                            for it in items
                        ]
                    },
                )
            if action == "export" and method == "GET":
                return httpx.Response(200, content=b"MOCK_SAFETENSORS_DELTA_BYTES")

        return httpx.Response(404, json={"detail": f"Unhandled mock route: {method} {path}"})

    return httpx.MockTransport(handler)


class _FallbackBranch:
    """Signature-compatible fallback branch client used when weightlabs-waiter is absent."""

    def __init__(self, client: "_FallbackClient", info: dict[str, Any]):
        self.client = client
        self.info = info
        self.branch_id = info["branch_id"]

    def refresh(self) -> dict[str, Any]:
        self.info = self.client._req("GET", f"/v1/branches/{self.branch_id}")
        return self.info

    def delete(self) -> dict[str, Any]:
        return self.client._req("DELETE", f"/v1/branches/{self.branch_id}")

    def fork(self, *, name: str | None = None) -> "_FallbackBranch":
        info = self.client._req("POST", f"/v1/branches/{self.branch_id}/fork", json={"name": name})
        return _FallbackBranch(self.client, info)

    def revert(self) -> dict[str, Any]:
        out = self.client._req("POST", f"/v1/branches/{self.branch_id}/revert")
        self.refresh()
        return out

    def apply_patches(self, patches: list[dict[str, Any]], *, message: str = "patch") -> dict[str, Any]:
        out = self.client._req("POST", f"/v1/branches/{self.branch_id}/patches", json={"patches": patches, "message": message})
        self.refresh()
        return out

    def apply_memit(self, layer: int | None = None, facts: list[dict[str, Any]] | None = None, *, layers: list[int] | None = None, lambda_cov: float = 200.0, message: str = "memit") -> dict[str, Any]:
        return self.apply_patches(
            [{"kind": "memit", "layer": layer, "layers": layers, "facts": facts or [], "lambda_cov": lambda_cov}],
            message=message,
        )

    def patch_heads(self, layer: int, heads: list[int], *, proj: str = "o", mode: str = "zero", scale: float = 0.0, message: str = "head_patch") -> dict[str, Any]:
        return self.apply_patches(
            [{"kind": "head_patch", "layer": layer, "proj": proj, "heads": heads, "mode": mode, "scale": scale}],
            message=message,
        )

    def import_lora(self, repo_id: str, *, revision: str | None = None, subfolder: str | None = None, scale: float = 1.0, message: str | None = None) -> dict[str, Any]:
        out = self.client._req("POST", f"/v1/branches/{self.branch_id}/import_lora", json={"repo_id": repo_id, "revision": revision, "subfolder": subfolder, "scale": scale, "message": message})
        self.refresh()
        return out

    def diff(self, other_branch: Any = None, *, top_k_sv: int = 4) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/diff", json={"other_branch_id": other_branch, "top_k_sv": top_k_sv})

    def trace(self, inputs: list[str], *, layers: list[int] | None = None, top_k: int = 8, logit_lens: bool = False) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/trace", json={"inputs": inputs, "layers": layers, "top_k": top_k, "logit_lens": logit_lens})

    def causal_scan(self, clean_prompts: list[str], corrupted_prompts: list[str], *, target_token: str | None = None, target_token_id: int | None = None, granularity: str = "layer", layers: list[int] | None = None) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/causal_scan", json={"clean_prompts": clean_prompts, "corrupted_prompts": corrupted_prompts, "target_token": target_token, "target_token_id": target_token_id, "granularity": granularity, "layers": layers})

    def intervene(self, inputs: list[str], *, zero_heads: list[list[int]] | None = None, zero_mlp_neurons: list[list[int]] | None = None, top_k: int = 8) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/intervene", json={"inputs": inputs, "zero_heads": zero_heads or [], "zero_mlp_neurons": zero_mlp_neurons or [], "top_k": top_k})

    def grad_probe(self, examples: list[dict[str, Any]], target_params: list[str], *, top_k_svd: int = 8) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/grad_probe", json={"examples": examples, "target_params": target_params, "top_k_svd": top_k_svd})

    def exec_python(self, code: str, *, auto_commit: bool = True, commit_message: str = "sandbox_exec", timeout_s: float | None = None) -> dict[str, Any]:
        out = self.client._req("POST", f"/v1/branches/{self.branch_id}/sandbox_exec", json={"code": code, "auto_commit": auto_commit, "commit_message": commit_message, "timeout_s": timeout_s})
        if out.get("committed_commit_id"):
            self.refresh()
        return out

    def eval_drift(self, *, use_prefix_cache: bool = True, prompts: list[str] | None = None) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/eval_drift", json={"use_prefix_cache": use_prefix_cache, "prompts": prompts})

    def sample(self, prompts: list[str], *, max_new_tokens: int = 24, temperature: float = 0.0, top_p: float = 1.0) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/sample", json={"prompts": prompts, "max_new_tokens": max_new_tokens, "temperature": temperature, "top_p": top_p})

    def logprobs(self, items: list[dict[str, Any]], *, top_k_logprobs: int = 0, use_prefix_cache: bool = True, compare_base: bool = False) -> dict[str, Any]:
        return self.client._req("POST", f"/v1/branches/{self.branch_id}/logprobs", json={"items": items, "top_k_logprobs": top_k_logprobs, "use_prefix_cache": use_prefix_cache, "compare_base": compare_base})

    def export_safetensors(self, out_path: str | Path | None = None, *, fmt: str = "delta") -> bytes:
        resp = self.client._http.request("GET", f"/v1/branches/{self.branch_id}/export", params={"format": fmt})
        resp.raise_for_status()
        if out_path is not None:
            Path(out_path).write_bytes(resp.content)
        return resp.content


class _FallbackClient:
    """Signature-compatible fallback client backed by ``httpx.MockTransport``."""

    def __init__(self, transport: httpx.MockTransport):
        self._http = httpx.Client(base_url="https://api.waiter.test", transport=transport)

    def _req(self, method: str, path: str, **kwargs: Any) -> Any:
        resp = self._http.request(method, path, **kwargs)
        resp.raise_for_status()
        return resp.json()

    def close(self) -> None:
        self._http.close()

    def load_model(self, model_id: str, *, alias: str | None = None, precompute_caches: bool = False) -> dict[str, Any]:
        return self._req("POST", "/v1/models/load", json={"model_id": model_id, "alias": alias, "precompute_caches": precompute_caches})

    def tensor_svd(self, model_id: str, param: str, *, top_k: int = 16, include_vectors: bool = False) -> dict[str, Any]:
        return self._req("GET", "/v1/model_ops/svd", params={"model_id": model_id, "param": param, "top_k": top_k, "include_vectors": include_vectors})

    def layer_gram(self, model_id: str, layer: int, *, kind: str = "mlp_in", top_k_eigs: int = 16, include_matrix: bool = False, prompts: list[str] | None = None) -> dict[str, Any]:
        return self._req("POST", "/v1/model_ops/gram", json={"model_id": model_id, "layer": layer, "kind": kind, "top_k_eigs": top_k_eigs})

    def project_vocab(self, model_id: str, vector: list[float], *, apply_final_norm: bool = True, top_k: int = 16) -> dict[str, Any]:
        return self._req("POST", "/v1/model_ops/project_vocab", json={"model_id": model_id, "vector": vector, "apply_final_norm": apply_final_norm, "top_k": top_k})

    def create_branch(self, model_id: str, *, name: str | None = None) -> _FallbackBranch:
        info = self._req("POST", "/v1/branches", json={"model_id": model_id, "name": name})
        return _FallbackBranch(self, info)

    def batch_score(self, items: list[tuple[Any, list[dict[str, Any]]]], *, use_prefix_cache: bool = True) -> dict[str, Any]:
        payload = [{"branch_id": b.branch_id if hasattr(b, "branch_id") else b, "items": b_items} for b, b_items in items]
        return self._req("POST", "/v1/batch/score", json={"items": payload, "use_prefix_cache": use_prefix_cache})


@pytest.fixture
def mock_waiter():
    """Return ``(client, state)`` backed by ``httpx.MockTransport`` (real WaiterClient when installed)."""
    state = MockWaiterState()
    transport = build_mock_transport(state)
    try:
        from waiter import WaiterClient

        client: Any = WaiterClient(base_url="https://api.waiter.test", api_key="wtr_test_mock")
        client._client.close()
        client._client = httpx.Client(base_url="https://api.waiter.test", transport=transport)
    except ImportError:
        client = _FallbackClient(transport)
    try:
        yield client, state
    finally:
        client.close()
