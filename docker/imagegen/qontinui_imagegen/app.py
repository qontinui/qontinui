"""The image facade: OpenAI-compatible ``/v1/images/*`` over the engine (plan Phase 10, PD1).

llama-swap (pinned v277) routes ``POST /v1/images/generations`` by the JSON body's ``model``
and ``POST /v1/images/edits`` by the multipart form's ``model`` field, and with
``useModelName`` unset it forwards the alias unchanged, so the facade picks the recipe from
it. Images are identified by their bytes, never by a declared type or a field's position:
v217 rebuilt the form from Go maps, losing field order across keys and re-typing every file
as ``application/octet-stream``. v277 forwards both as sent (measured 2026-12-13,
``docker/llama-swap/validation/measure_routing.py``), so a client may rely on neither and
lose nothing.

Wire:

* ``POST /v1/images/generations`` (JSON) and ``POST /v1/images/edits`` (multipart) answer
  ``{"created", "data": [{"b64_json", "qontinui_provenance"}], "output_format", "size"}``;
* with ``stream: true`` they answer server-sent events under OpenAI's names --
  ``image_generation.completed`` / ``image_edit.completed`` carrying ``b64_json`` and
  ``qontinui_provenance`` -- preceded by the namespaced progress extensions
  ``qontinui.queued {position}`` and ``qontinui.running {step, total}``, or an ``error``
  event carrying the refusal envelope (:mod:`qontinui_imagegen.errors`);
* ``GET /health`` is llama-swap's ``checkEndpoint``: 200 when ready, 503 with
  ``{"progress": <0..1>}`` while a weight verification runs (llama-swap waits for the 200;
  at v277 a 20 s 503-with-progress start was measured to end in a served first request);
* ``GET /qontinui/status`` reports the switch, the card and what is resident (read-only),
  and ``recipes``: ``{<recipe id>: <sha256 hex>}`` for EVERY recipe the catalogue loaded
  (those reachable only through a request's ``recipe`` as well as the aliases' defaults).
  Each value is ``Catalogue.recipe_hashes[id]``, the very string a generated image's
  ``qontinui_provenance.recipe.hash`` carries, so a client (qontinui-studio's preflight)
  can compare it with ``recipe_hash`` over the manifest it holds and skip generating when
  the two disagree. It is computed once at startup from the files on disk, so it is stable
  for the process's life and changes only on a restart after a hashed field of a recipe, or
  of a manifest entry it references, changes (``description`` and the licence-only fields
  are not hashed).
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.datastructures import UploadFile

from qontinui_imagegen import errors, marker, provenance
from qontinui_imagegen.admission import AdmissionController, Ticket
from qontinui_imagegen.config import (
    LISTENER_ENV,
    FacadeConfig,
    listener_attestation,
    machine_switch,
)
from qontinui_imagegen.engine import (
    Engine,
    EngineOutOfMemory,
    HostMemory,
    JobInterrupted,
    Rendered,
)
from qontinui_imagegen.jobs import Catalogue, InputImage, JobPlan, build_plan, decode_input
from qontinui_imagegen.weights import WeightsError, WeightVerifier

#: When the card is held out of band, how long to wait before retrying: llama-swap's ttl for
#: its other entries (config.yaml), after which an idle resident model is unloaded.
OUT_OF_BAND_RETRY_S = 300.0
COMPLETED_EVENT = {"generations": "image_generation.completed", "edits": "image_edit.completed"}
MEDIA_TYPES = {"png": "image/png", "svg": "image/svg+xml"}
IMAGE_FIELDS = ("image", "image[]")
#: How often a non-streaming request checks whether its client is still connected.
DISCONNECT_POLL_S = 1.0


def _sse(event: str, data: Mapping[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


def _refusal(error: errors.FacadeError) -> JSONResponse:
    return JSONResponse(error.body(), status_code=error.status, headers=error.headers())


def host_memory_notices(catalogue: Catalogue, memory: HostMemory | None) -> list[str]:
    """Startup notices for every model the host cannot hold under model_cpu_offload.

    Not a startup refusal: the other aliases serve, and those models answer the typed
    ``host_memory_insufficient`` / ``host_memory_unreadable`` per request. A notice makes
    that discoverable before the first request does.
    """
    reserve = catalogue.config.host_reserve_mib
    notices = []
    for model_id in sorted(catalogue.config.models):
        need = catalogue.host_need_mib([model_id])
        if need == 0:
            continue
        if memory is None:
            notices.append(
                f"notice: {model_id} keeps {need} MiB of weights in host memory "
                "(model_cpu_offload) and host memory could not be read, so its requests "
                "answer `failed` (host_memory_unreadable)"
            )
        elif need + reserve > memory.total_mib:
            notices.append(
                f"notice: {model_id} keeps {need} MiB of weights in host memory "
                f"(model_cpu_offload) and the facade needs {reserve} MiB beside them, more "
                f"than the {memory.total_mib} MiB this host gives it, so its requests answer "
                "`failed` (host_memory_insufficient)"
            )
    return notices


class Facade:
    """The request path: switch, plan, admission, verification, the VRAM check, the job."""

    def __init__(
        self,
        catalogue: Catalogue,
        engine: Engine,
        verifier: WeightVerifier,
        admission: AdmissionController,
        *,
        environ: Mapping[str, str] | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        random_seed: Callable[[], int] | None = None,
    ) -> None:
        self.catalogue = catalogue
        self.config: FacadeConfig = catalogue.config
        self.engine = engine
        self.verifier = verifier
        self.admission = admission
        self.environ = os.environ if environ is None else environ
        self.monotonic = monotonic
        self.random_seed = random_seed
        # One job on the card at a time: every engine call runs on this one thread.
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="imagegen-card")
        self._tasks: set[asyncio.Future[None]] = set()

    # --- the switch ------------------------------------------------------------------------

    def check_switch(self) -> None:
        """The machine switch, then the listener attestation (rule R-bind)."""
        switch = machine_switch(self.environ)
        if switch.enabled:
            if listener_attestation(self.environ) is None:
                raise errors.disabled(
                    "listener_not_attested",
                    f"no deployment attested that llama-swap's listener is loopback-only "
                    f"({LISTENER_ENV} is {self.environ.get(LISTENER_ENV)!r}); the facade has no "
                    "authentication of its own, so it serves only behind a loopback listener "
                    "(rule R-bind) -- apply the loopback override in "
                    "docker/llama-swap/README.md",
                )
            return
        if switch.recognised:
            raise errors.disabled(
                "machine_switch_off",
                "image generation is switched off on this machine (QONTINUI_IMAGEGEN=0)",
            )
        raise errors.disabled(
            "machine_switch_unrecognised",
            f"QONTINUI_IMAGEGEN={switch.raw!r} is not 0 or 1, so image generation is off on "
            "this machine until it is set to one of them",
        )

    # --- the job, on the card's thread ------------------------------------------------------

    def _should_stop(self, ticket: Ticket) -> Callable[[], bool]:
        def stop() -> bool:
            deadline = ticket.deadline()
            return ticket.cancelled.is_set() or (
                deadline is not None and self.monotonic() > deadline
            )

        return stop

    def _check_host_memory(self, plan: JobPlan) -> None:
        """Before a cold load of a model_cpu_offload model: can the host hold all of it?

        Such a model keeps every weight in host memory (34.7 GiB for Qwen-Image), and a load
        past what the host can give is not refused by anything else: inside the WSL VM's
        container it is OOM-killed, and the kill can take a neighbour on the box with it.

        The process itself needs ``host_reserve_mib`` beside the weights. Weights plus that
        reserve past the host's (or the container limit's) total can never fit: ``failed``.
        Otherwise a shortfall in what is available now is other processes' usage: ``busy``.
        The part of the reserve this process already holds is already outside "available",
        so only the rest of it is asked of what is free.
        """
        need = self.catalogue.host_need_mib(plan.model_ids)
        if need == 0:
            return
        memory = self.engine.host_memory()
        if memory is None:
            raise errors.failed(
                "host_memory_unreadable",
                f"this job keeps {need} MiB of weights in host memory, and how much the host "
                "has could not be read, so the load was not attempted",
            )
        reserve = self.config.host_reserve_mib
        if need + reserve > memory.total_mib:
            raise errors.failed(
                "host_memory_insufficient",
                f"this job keeps {need} MiB of weights in host memory (model_cpu_offload) and "
                f"the facade needs {reserve} MiB beside them, more than the "
                f"{memory.total_mib} MiB this host gives it; it cannot run here",
                need_mib=need,
                reserve_mib=reserve,
                total_mib=memory.total_mib,
            )
        wanted = need + max(0, reserve - memory.own_rss_mib)
        if wanted > memory.available_mib:
            raise errors.busy(
                "host_memory_held_by",
                f"this job needs {wanted} MiB of host memory free ({need} MiB of weights plus "
                f"the rest of the facade's reserve) and {memory.available_mib} MiB is; other "
                "processes hold the rest",
                OUT_OF_BAND_RETRY_S,
                host_memory_held_by="out_of_band",
                available_mib=memory.available_mib,
                need_mib=wanted,
            )

    def execute(
        self, plan: JobPlan, ticket: Ticket, on_step: Callable[[int, int], None]
    ) -> list[Rendered]:
        """Verify weights, check VRAM, run. Raises :class:`errors.FacadeError` on refusal."""
        cold = self.engine.resident_key() != plan.resident_key
        ticket.begin_load(self.monotonic(), self.catalogue.expected_load_s(plan, cold=cold))
        if cold:
            # Only one pipeline is resident at a time: release ours before measuring, so
            # memory the facade itself holds -- VRAM or host -- is never out of band. The
            # host check runs before verification, so a load that can never fit here does
            # not hash its weights (about 57 GB for a Qwen model) first.
            self.engine.release()
            self._check_host_memory(plan)
        for model_id in plan.model_ids:
            try:
                self.verifier.verify_model(model_id)
            except WeightsError as error:
                raise errors.failed(
                    "weights_unverified",
                    f"the weights of {error.model} are not the pinned bytes, so they are not "
                    f"served: {'; '.join(error.problems)}",
                    model=error.model,
                ) from error
        if cold:
            free = self.engine.free_vram_mib()
            if free is None:
                raise errors.failed(
                    "vram_unreadable",
                    "free VRAM could not be read, so a load could not be checked against it",
                )
            need = (
                self.catalogue.vram_need_mib(plan.model_ids) + self.config.vram_desktop_reserve_mib
            )
            if free < need:
                raise errors.busy(
                    "vram_held_by",
                    f"{free} MiB of VRAM is free after the facade released its own pipeline; "
                    f"this job needs {need} MiB (its models plus the desktop reserve), so "
                    "another GPU owner holds the card",
                    OUT_OF_BAND_RETRY_S,
                    vram_held_by="out_of_band",
                    free_mib=free,
                    need_mib=need,
                )
        total = plan.total_steps
        done = 0

        def step() -> None:
            nonlocal done
            done += 1
            on_step(min(done, total), total)

        try:
            return self.engine.run(
                plan,
                step,
                self._should_stop(ticket),
                lambda: ticket.begin_compute(self.monotonic()),
            )
        except JobInterrupted as error:
            if ticket.cancelled.is_set():
                raise errors.failed(
                    "client_gone", "the client went away; the job was stopped"
                ) from error
            raise errors.failed(
                "interactive_gpu_seconds_cap",
                f"the job ran past the interactive cap of "
                f"{self.config.admission.interactive_gpu_seconds_cap:.0f} GPU seconds; send "
                "priority 'bulk' for heavier work",
            ) from error
        except EngineOutOfMemory as error:
            self.engine.release()
            raise errors.failed("out_of_memory", f"the card ran out of memory: {error}") from error
        except Exception:
            self.engine.release()  # whatever broke, never leave a half-loaded pipeline resident
            raise

    # --- results ----------------------------------------------------------------------------

    def encode(self, plan: JobPlan, outputs: Sequence[Rendered]) -> list[dict[str, Any]]:
        items = []
        versions = self.engine.versions()
        for index, output in enumerate(outputs):
            if output.svg is not None:
                data = marker.mark_svg(output.svg).encode("utf-8")
            else:
                data = marker.encode_png(output.image)
            items.append(
                {
                    "b64_json": base64.b64encode(data).decode("ascii"),
                    "qontinui_provenance": provenance.build(
                        self.catalogue,
                        plan,
                        candidate_index=index,
                        seed=output.seed,
                        engine_versions=versions,
                    ),
                    "qontinui_media_type": MEDIA_TYPES[plan.output_format],
                    "size": f"{output.width}x{output.height}",
                }
            )
        return items

    # --- the request ------------------------------------------------------------------------

    async def _run_job(
        self, plan: JobPlan, ticket: Ticket, events: asyncio.Queue[tuple[str, Any]]
    ) -> None:
        """Wait for the card if queued, run the job, and post every event to ``events``.

        A task of its own, so the card is released when the JOB ends whether or not anyone
        is still listening: a streaming client that never reads still frees the card.
        """
        loop = asyncio.get_running_loop()
        try:
            if ticket.queued:
                await events.put(("queued", 1))
                await self.admission.wait_turn(ticket)
            if ticket.cancelled.is_set():
                raise errors.failed("client_gone", "the client went away before its turn")

            def on_step(step: int, total: int) -> None:
                loop.call_soon_threadsafe(events.put_nowait, ("running", (step, total)))

            outputs = await loop.run_in_executor(self.executor, self.execute, plan, ticket, on_step)
            await events.put(("done", outputs))
        except errors.FacadeError as error:
            await events.put(("error", error))
        except asyncio.CancelledError:
            ticket.cancelled.set()
            raise
        except Exception as error:  # any other failure must still answer, or both paths hang
            await events.put(
                (
                    "error",
                    errors.failed(
                        "engine_error", f"the job failed: {type(error).__name__}: {error}"
                    ),
                )
            )
        finally:
            self.admission.abandon(ticket)
            self.admission.release(ticket)

    def _client_gone(self, ticket: Ticket, task: asyncio.Future[None]) -> None:
        """The client left: a queued job gives back its place; a running one stops."""
        ticket.cancelled.set()
        if ticket.started_at is None:
            self.admission.abandon(ticket)  # the place is free now, not when the task unwinds
            task.cancel()

    async def respond(
        self,
        route: str,
        body: Mapping[str, Any],
        inputs: Sequence[InputImage],
        disconnected: Callable[[], Awaitable[bool]] | None = None,
    ) -> Response:
        try:
            self.check_switch()
            plan = build_plan(self.catalogue, route, body, inputs, random_seed=self.random_seed)
            ticket = self.admission.admit(plan.priority)
        except errors.FacadeError as error:
            return _refusal(error)
        events: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        task = asyncio.ensure_future(self._run_job(plan, ticket, events))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        if plan.stream:
            return StreamingResponse(
                self._stream(plan, ticket, events, task),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        while True:
            try:
                kind, value = await asyncio.wait_for(events.get(), DISCONNECT_POLL_S)
            except TimeoutError:
                if disconnected is not None and await disconnected():
                    self._client_gone(ticket, task)
                    return _refusal(errors.failed("client_gone", "the client went away"))
                continue
            if kind == "error":
                return _refusal(value)
            if kind == "done":
                break
        items = self.encode(plan, value)
        return JSONResponse(
            {
                "created": int(time.time()),
                "data": items,
                "output_format": plan.output_format,
                "size": items[0]["size"] if items else None,
            }
        )

    async def _stream(
        self,
        plan: JobPlan,
        ticket: Ticket,
        events: asyncio.Queue[tuple[str, Any]],
        task: asyncio.Future[None],
    ) -> AsyncIterator[bytes]:
        finished = False
        try:
            while True:
                kind, value = await events.get()
                if kind == "queued":
                    yield _sse("qontinui.queued", {"type": "qontinui.queued", "position": value})
                elif kind == "running":
                    step, total = value
                    yield _sse(
                        "qontinui.running",
                        {"type": "qontinui.running", "step": step, "total": total},
                    )
                elif kind == "error":
                    finished = True
                    yield _sse("error", {"type": "error", **value.body()})
                    return
                else:
                    finished = True
                    item = self.encode(plan, value)[0]
                    event = COMPLETED_EVENT[plan.route]
                    yield _sse(
                        event,
                        {
                            "type": event,
                            "b64_json": item["b64_json"],
                            "created_at": int(time.time()),
                            "size": item["size"],
                            "output_format": plan.output_format,
                            "qontinui_media_type": item["qontinui_media_type"],
                            "qontinui_provenance": item["qontinui_provenance"],
                        },
                    )
                    return
        finally:
            if not finished:
                # The client stopped listening: give back a waiting place, or stop the
                # running job at its next step.
                self._client_gone(ticket, task)


async def _edit_inputs(request: Request) -> tuple[dict[str, Any], list[InputImage]]:
    form = await request.form()
    body: dict[str, Any] = {}
    files: dict[str, list[bytes]] = {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            files.setdefault(key, []).append(await value.read())
        elif key in body:
            raise errors.invalid("repeated_field", f"form field {key!r} is sent twice", key)
        else:
            body[key] = value
    if "mask" in files or "mask" in body:
        raise errors.invalid("mask_unsupported", "no recipe here inpaints under a mask", "mask")
    unknown_files = sorted(set(files) - set(IMAGE_FIELDS))
    if unknown_files:
        raise errors.invalid(
            "unknown_parameter", f"unexpected file field(s) {unknown_files}", unknown_files[0]
        )
    if len([key for key in IMAGE_FIELDS if key in files]) > 1:
        raise errors.invalid(
            "ambiguous_image_order",
            "send every input image under ONE field name (image or image[]): llama-swap "
            "rebuilds the form and keeps the order within a field, not across fields",
            "image",
        )
    if "n" in body and isinstance(body["n"], str) and body["n"].isdigit():
        body["n"] = int(body["n"])
    key = next((name for name in IMAGE_FIELDS if name in files), None)
    inputs = [decode_input(data, key or "image") for data in files.get(key or "", [])]
    return body, inputs


def create_app(facade: Facade) -> FastAPI:
    app = FastAPI(title="qontinui image facade", docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/health")
    async def health() -> Response:
        progress = facade.verifier.progress
        if progress.active:
            return JSONResponse(
                {"status": "verifying_weights", "progress": round(progress.fraction, 4)},
                status_code=503,
            )
        return JSONResponse({"status": "ok"})

    @app.get("/qontinui/status")
    async def status() -> Response:
        switch = machine_switch(facade.environ)
        return JSONResponse(
            {
                "listener": listener_attestation(facade.environ),
                "switch": {
                    "enabled": switch.enabled,
                    "raw": switch.raw,
                    "recognised": switch.recognised,
                },
                "admission": facade.admission.snapshot(),
                "resident": facade.engine.resident_key(),
                "engine": facade.engine.name,
                "aliases": list(facade.catalogue.aliases),
                "verified_models": sorted(facade.verifier.verified),
                # The hash stamped into qontinui_provenance.recipe.hash, per loaded recipe.
                "recipes": dict(sorted(facade.catalogue.recipe_hashes.items())),
            }
        )

    @app.post("/v1/images/generations")
    async def generations(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return _refusal(errors.invalid("invalid_json", "the request body is not JSON"))
        if not isinstance(body, dict):
            return _refusal(errors.invalid("invalid_json", "the request body is a JSON object"))
        return await facade.respond("generations", body, (), request.is_disconnected)

    @app.post("/v1/images/edits")
    async def edits(request: Request) -> Response:
        if not request.headers.get("content-type", "").startswith("multipart/form-data"):
            return _refusal(
                errors.invalid(
                    "multipart_required",
                    "POST /v1/images/edits takes multipart/form-data, as OpenAI's does",
                )
            )
        try:
            facade.check_switch()  # the switch answers before the upload is even read
            body, inputs = await _edit_inputs(request)
        except errors.FacadeError as error:
            return _refusal(error)
        return await facade.respond("edits", body, inputs, request.is_disconnected)

    return app
