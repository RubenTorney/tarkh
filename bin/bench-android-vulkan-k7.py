#!/usr/bin/env python3
"""Compare an Inkling K7 CPU baseline with an explicitly requested GPU route."""
import argparse
import contextlib
import json
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import time
from urllib.request import Request, urlopen


def dynamic_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Target:
    def __init__(self, args):
        self.adb = [args.adb] if args.adb else []
        if self.adb and args.serial:
            self.adb += ["-s", args.serial]
        self.remote_port = args.remote_port

    def command(self, args, report_pid=False):
        if not self.adb:
            return args
        if report_pid:
            script = 'printf "quanta-bench-pid:%s\\n" "$$"; exec "$@"'
            args = ["sh", "-c", script, "quanta-bench", *args]
        return [*self.adb, "shell", shlex.join(args)]

    @contextlib.contextmanager
    def port(self):
        if not self.adb:
            yield dynamic_port(), None
            return
        local_port = subprocess.check_output(
            [*self.adb, "forward", "tcp:0", f"tcp:{self.remote_port}"],
            timeout=10, text=True,
        ).strip()
        try:
            yield int(local_port), self.remote_port
        finally:
            subprocess.run([*self.adb, "forward", "--remove", f"tcp:{local_port}"],
                           timeout=10, check=False, capture_output=True)

    def stop(self, process, log):
        if process.poll() is not None:
            return
        if self.adb:
            match = re.search(r"^quanta-bench-pid:(\d+)", log.read_text(errors="replace"), re.M)
            if match:
                subprocess.run(self.command(["kill", "-TERM", match[1]]),
                               timeout=10, check=False, capture_output=True)
        if process.poll() is None:
            process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


class Client:
    def __init__(self, port, key, timeout):
        self.root = f"http://127.0.0.1:{port}"
        self.headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
        self.timeout = timeout

    def request(self, route, body=None, timeout=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(f"{self.root}/{route}", data=data, headers=self.headers)
        return urlopen(request, timeout=timeout or self.timeout)

    def json(self, route, body=None, timeout=None):
        with self.request(route, body, timeout) as response:
            return json.load(response)

    def tokenize(self, text, specials=False):
        return self.json("tokenize", {
            "content": text, "add_special": specials, "parse_special": True,
        })["tokens"]


def validate_placement(log, model_device, layers, buffer):
    experts = re.search(r"n_expert_used\s*=\s*([0-9]+)", log)
    if not experts or int(experts[1]) != 7:
        raise RuntimeError("The engine did not report an Inkling K7 model.")
    match = re.search(r"offloaded\s+(\d+)/\d+ layers to GPU", log)
    actual = int(match[1]) if match else 0
    if not model_device and actual:
        raise RuntimeError(f"CPU baseline unexpectedly offloaded {actual} layers.")
    if model_device and layers > 0 and actual != layers:
        raise RuntimeError(f"Requested {layers} GPU layers, engine reported {actual}.")
    if buffer:
        name = re.escape(buffer)
        override = rf"tensor output\.weight .*buffer type overridden to {name}\b"
        allocated = rf"\b{name}\s+model buffer size\s*=\s*[0-9]*[1-9]"
        if not re.search(override, log) or not re.search(allocated, log):
            raise RuntimeError(f"No allocation evidence for output.weight on {buffer}.")
    return {"offloaded_layers": actual, "output_buffer_override": buffer}


@contextlib.contextmanager
def server(target, args, label, binary, device, layers=0, buffer=None):
    log = args.output / f"{label}.log"
    key = secrets.token_hex(24)
    with target.port() as (port, remote_port), log.open("w") as handle:
        command = [binary, "--host", "127.0.0.1", "--port", str(remote_port or port),
                   "--api-key", key, "-m", args.model, "--alias", "quanta-local",
                   "-c", str(args.context), "-np", "1", "-b", "64", "-ub", "32",
                   "-t", str(args.threads), "-tb", str(args.threads_batch),
                   "--device", device or "none", "-ngl", str(layers), "--fit", "off",
                   "--offline", "--jinja", "--no-webui", "--reasoning-format", "auto",
                   "--no-ui-mcp-proxy", "--poll", "0", "--no-warmup", "--no-repack",
                   "--cache-ram", "0", "-fa", "on", "-ctk", args.cache,
                   "-ctv", args.cache, "-lv", "4"]
        if getattr(args, "galaxy_mmap", False):
            command += ["--load-mode", "mmap", "--no-host", "--no-op-offload",
                        "-C", "0xfc", "-Cb", "0xfc", "--cpu-strict", "1",
                        "--cpu-strict-batch", "1", "--ctx-checkpoints", "0"]
        if getattr(args, "host_kv", False):
            command += ["--no-kv-offload"]
        if buffer:
            command += ["-ot", f"^output[.]weight$={buffer}"]
            if layers == 0:
                command += ["--no-op-offload", "--no-kv-offload"]
        process = subprocess.Popen(target.command(command, report_pid=True),
                                   stdout=handle, stderr=subprocess.STDOUT)
        try:
            client = Client(port, key, args.timeout)
            started = time.monotonic()
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited with status {process.returncode}.")
                try:
                    if client.json("health", timeout=1).get("status") == "ok":
                        break
                except OSError:
                    pass
                if time.monotonic() - started > args.timeout:
                    raise TimeoutError("Model startup timed out.")
                time.sleep(0.25)
            placement = validate_placement(log.read_text(errors="replace"), device, layers, buffer)
            placement["startup_s"] = time.monotonic() - started
            yield client, placement
        finally:
            target.stop(process, log)


CORPUS = (
    "The village library is moving into the former railway station next month. "
    "The reading room will keep the oak shelves, and the platform will be used for a weekly market. "
    "Volunteers will label donated books and help readers move their reservations."
)


def measure(client, length, repetition, generation, bias, settings):
    def tokenize_prefix(chars):
        question = "Explain the following announcement in clear English.\n\n" + (CORPUS * 20)[:chars]
        request = {**settings, "messages": [{"role": "user", "content": question}]}
        rendered = client.json("apply-template", request)["prompt"]
        return client.tokenize(rendered, specials=True)

    low, high = 0, len(CORPUS) * 20
    while low < high:
        middle = (low + high) // 2
        if len(tokenize_prefix(middle)) < length:
            low = middle + 1
        else:
            high = middle
    prompt = tokenize_prefix(low)
    if abs(len(prompt) - length) > 2:
        raise RuntimeError(f"Cannot create a {length}-token prompt.")
    started = time.monotonic()
    tokens, pieces, timings, first = [], [], None, None
    with client.request("completion", {
        "prompt": prompt, "cache_prompt": False, "stream": True,
        "n_predict": generation, "return_tokens": True, "ignore_eos": True,
        "temperature": 0, "seed": 42115, "logit_bias": bias,
    }) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            content = event.get("content") or ""
            if content and first is None:
                first = time.monotonic() - started
            pieces.append(content)
            tokens.extend(event.get("tokens", []))
            timings = event.get("timings") or timings
    if (first is None or timings is None or timings.get("cache_n", 0) != 0
            or timings["prompt_n"] != len(prompt) or len(tokens) != generation):
        raise RuntimeError(f"Incomplete or cached measurement: {timings!r}, {len(tokens)} tokens.")
    return {"input_tokens": prompt, "output_tokens": tokens, "repeat": repetition,
            "text": "".join(pieces), "ttft_s": first,
            "wall_s": time.monotonic() - started, "timings": timings}


def run_profile(target, args, label, binary, device=None, layers=0, buffer=None):
    with server(target, args, label, binary, device, layers, buffer) as (client, placement):
        thinking = client.tokenize("<|content_thinking|>")
        if len(thinking) != 1:
            raise RuntimeError("The expected Inkling thinking token is missing.")
        bias = {str(thinking[0]): -100}
        settings = {"model": "quanta-local", "temperature": 0, "seed": 42115,
                    "logit_bias": bias, "cache_prompt": False, "chat_template_kwargs": {
                        "think": False, "enable_thinking": False,
                        "effort": "none", "reasoning_effort": "none",
                    }}
        chat = client.json("v1/chat/completions", {**settings, "max_tokens": 24,
            "messages": [{"role": "user", "content": "Reply with only the following code: QUANTA-728"}]})
        answer = chat["choices"][0]["message"].get("content", "")
        if answer.strip() != "QUANTA-728":
            raise RuntimeError(f"QUANTA-728 chat check returned {answer!r}.")
        samples = [measure(client, length, repeat, args.decode, bias, settings)
                   for repeat in range(args.repeats) for length in args.prompt_tokens]
        return {"route": device or "CPU", "placement": placement, "binary": binary,
                "smoke_reply": answer, "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, help="Vulkan or OpenCL engine path on the target")
    parser.add_argument("--cpu-binary", help="Separate CPU engine path for an independent fallback")
    parser.add_argument("--model", required=True, help="Inkling Mobile K7 GGUF path on the target")
    parser.add_argument("--adb", help="adb executable, omitted for local Linux")
    parser.add_argument("--serial", help="ADB serial to target, if needed")
    parser.add_argument("--remote-port", type=int, default=18766)
    parser.add_argument("--device", help="Explicit GPU device, such as Vulkan0")
    parser.add_argument("--gpu-layers", type=int, default=4)
    parser.add_argument("--galaxy-mmap", action="store_true",
                        help="Use the Galaxy S24 Ultra test settings: mmap, CPU mask 0xfc, "
                             "explicit GPU placement and no context checkpoints")
    parser.add_argument("--host-kv", action="store_true",
                        help="Keep the attention cache and its operations on the host")
    parser.add_argument("--output-on-device", metavar="BUFFER",
                        help="Force just output.weight or add it to layer offload")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--cache", choices=["f16", "q8_0"], default="f16")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--threads-batch", type=int, default=6)
    parser.add_argument("--prompt-tokens", type=int, nargs="+", default=[64, 256])
    parser.add_argument("--decode", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=180)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.serial and not args.adb:
        parser.error("--serial requires --adb")
    if args.adb and not 1 <= args.remote_port <= 65535:
        parser.error("--remote-port must be between 1 and 65535")
    if args.device and (not 0 <= args.gpu_layers <= 49 or not (args.gpu_layers or args.output_on_device)):
        parser.error("GPU route requires 1–49 layers or --output-on-device with 0 layers")
    if args.output_on_device and not args.device:
        parser.error("--output-on-device requires --device")
    if (min(args.threads, args.threads_batch, args.decode, args.repeats, args.timeout) < 1
            or min(args.prompt_tokens) < 32 or max(args.prompt_tokens) + args.decode + 2 >= args.context):
        parser.error("Invalid prompt, context, generation or repetition size")
    args.output.mkdir(parents=True, exist_ok=True)
    target = Target(args)
    results = {"model": args.model, "context": args.context, "cache": args.cache,
               "threads": args.threads, "threads_batch": args.threads_batch,
               "requested_gpu": args.device, "profiles": {}}
    output = args.output / "results.json"

    def save():
        output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")

    cpu = run_profile(target, args, "cpu", args.cpu_binary or args.binary)
    results["profiles"]["cpu"] = cpu
    save()
    if args.device:
        try:
            probe = subprocess.run(target.command([args.binary, "--list-devices"]),
                                   capture_output=True, text=True, timeout=args.timeout)
            listing = probe.stdout + probe.stderr
            (args.output / "devices.log").write_text(listing)
            if probe.returncode or not re.search(rf"^\s*{re.escape(args.device)}\s*:", listing, re.M):
                raise RuntimeError(f"Device {args.device} is unavailable.")
            gpu = run_profile(target, args, "gpu", args.binary, args.device, args.gpu_layers,
                              args.output_on_device)
            for base, candidate in zip(cpu["samples"], gpu["samples"]):
                if base["input_tokens"] != candidate["input_tokens"]:
                    raise RuntimeError("CPU and GPU used different input tokens.")
                compared_tokens = zip(base["output_tokens"], candidate["output_tokens"])
                first_difference = next(
                    (index for index, (cpu_token, gpu_token) in enumerate(compared_tokens)
                     if cpu_token != gpu_token),
                    None,
                )
                candidate["same_tokens_as_cpu"] = first_difference is None
                candidate["first_different_output_token"] = first_difference
            results["profiles"]["gpu"] = gpu
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            results["gpu_error"] = str(error)
        save()
    print(output)
    if results.get("gpu_error"):
        print(f"GPU trial failed, CPU baseline retained: {results['gpu_error']}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
