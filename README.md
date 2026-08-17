# NVIDIA RTX 6000 Power-Limit Test Harness

This project runs repeatable CUDA and tensor workloads at conservative GPU power limits while continuously recording NVIDIA sensor data. It is designed for NVIDIA RTX 6000 Ada Generation and NVIDIA RTX PRO 6000 Blackwell workstation cards.

The controller is **fail closed**:

- it accepts only a single explicitly selected RTX 6000-class GPU;
- it reads the device's supported minimum, maximum, and factory-default limits from `nvidia-smi`;
- it never permits a requested limit above 90% of the factory rating or above the limit already in force;
- it validates a power-limit change before starting a workload;
- it stops on sensor loss, excessive temperature, workload failure, or Ctrl-C;
- it restores the original power limit in a `finally` block and verifies the restoration;
- it never changes clocks, voltages, fan control, persistence mode, or firmware.
- it refuses to share the GPU with another compute process and requires three low-power, low-utilization idle samples before every point;
- it starts the workload only after the telemetry logger has durably written a safe sample;
- its native workload receives a Linux parent-death signal, so it cannot continue if the controller disappears.

No software can guarantee that hardware will never fail. This harness minimizes risk by using only the driver's supported power-limit interface and conservative thermal controls. Do not run it on a card with cooling faults, damaged power cabling, modified firmware, or an unsupported driver.

## Requirements

- Linux with a functioning NVIDIA production driver and `nvidia-smi`
- Python 3.9 or newer
- Permission to set the GPU power limit (commonly root/CAP_SYS_ADMIN)
- CUDA toolkit with `nvcc` and cuBLAS (already present on this rig under `/usr/local/cuda`)
- A C++ compiler and `make`

Build the native CUDA/cuBLAS workload:

```bash
cd /home/dylan/projects/power-limiting
make
```

The workload uses NVIDIA cuBLAS directly, avoiding a large framework dependency or a potentially mismatched bundled CUDA runtime.

## Desktop application

The GTK desktop application provides live temperature, power, utilization, and power-limit readings; conservative low/balanced/max-safe presets; a bounded wattage selector; confirmation before every change; and automatic CSV/JSONL session logging. The interface always runs unprivileged. A small root-owned PolicyKit helper performs the final safety checks and the single `nvidia-smi` write.

Install it once from an interactive SSH session or local terminal:

```bash
cd /home/dylan/projects/power-limiting
sudo ./install-desktop-app.sh
```

Then launch **RTX Power Limiter** from the Linux application menu. For X11 forwarding over SSH, connect with `ssh -X`, verify `echo "$DISPLAY"` is nonempty, and run `/usr/libexec/rtx-power-limiting/power_limit_ui.py` as the normal desktop user. PolicyKit authentication must be available in the graphical session.

The application logs every accepted sensor sample and every control event under `~/.local/state/rtx-power-limiter/<UTC-session>/`. It refuses to run as root. The installed helper is root-owned, accepts only a GPU index, exact UUID, numeric wattage, and bounded lease duration, and never executes a shell or user-supplied program.

Enable **Run CUDA and tensor benchmarks after applying** to start both guarded workloads after a power-limit change is verified. Choose an existing destination with the **Benchmark folder** picker. Each run creates a unique `rtx-benchmark-<UTC-time>` directory containing a manifest, event log, per-workload telemetry, stdout/stderr logs, and `workload.json` performance results. Each workload runs for 60 seconds. The desktop benchmark has a five-minute overall deadline and an **Emergency stop benchmark** button; either condition terminates and verifies the entire workload process group before cleanup proceeds.

Every desktop change is temporary. A single PolicyKit authorization starts a root helper plus an independent root guardian. They record the exact original limit before the driver write and restore it when the benchmark ends, the user presses Restore/Emergency Stop, the UI or helper exits, or the bounded lease expires. Non-benchmark changes expire within 15 minutes; benchmark leases expire within six minutes. The guardian stores a private recovery record under `/run/rtx-power-limiter`, retries restoration only after the GPU is cool and has no compute process, and uses compare-and-swap checks so it will not overwrite a later administrator change. Stale records are quarantined for diagnosis. A reboot normally resets the driver setting and clears `/run`.

The UI cannot select a value below the driver minimum, above the limit already in force, or above 90% of factory power (540 W on a 600 W card), even if the driver supports more. Before every change, the helper independently re-identifies the GPU and requires three cool, low-power, low-utilization samples, no CUDA compute processes, healthy fans/sensors, no thermal or power-brake event, and an unchanged current limit. It repeats identity, process, and sensor checks immediately before the write, verifies the applied limit, and rolls back on any uncertain result. During a benchmark it continuously checks temperature, power draw, enforced/requested limits, throttling/braking, sensor availability, and compute-process exclusivity.

These controls reduce risk but cannot guarantee that hardware will never fail. If the UI reports a **CRITICAL** restoration failure, stop other GPU work and immediately inspect `nvidia-smi`; retaining a lower cap is safer than raising it while a workload cannot be confirmed stopped.

For datacenter-style health diagnostics, NVIDIA DCGM is a useful optional addition. Run its diagnostics separately before this harness if your RTX model and installed driver are supported. DCGM is not required and this project does not install or alter system drivers.

## Mandatory preflight

Inspect the driver and available device first:

```bash
nvidia-smi
python3 gpu_power_test.py probe --gpu 0
python3 -m unittest discover -s tests -v
```

The probe prints the exact card name, UUID, and driver-reported power range. Stop if the device identity is not the intended workstation RTX 6000, if any sensor is unavailable, or if temperatures/fans are abnormal at idle.

Run a dry run next. It validates the plan but does not change the card or launch a workload:

```bash
python3 gpu_power_test.py run --gpu 0 --power-limits 250,300 --workloads cuda,tensor --duration 60 --dry-run
```

## Running tests

Power-limit changes require administrator privileges on this host. Use the same Python 3 interpreter that passed preflight:

```bash
sudo "$(command -v python3)" gpu_power_test.py run \
  --gpu 0 \
  --power-limits 250,300 \
  --workloads cuda,tensor \
  --duration 120 \
  --sample-interval 0.5 \
  --max-temperature 75
```

Use only values shown by `probe`. Strict mode additionally caps tests at 90% of factory rating (540 W on this 600 W card) and will never raise an existing administrative cap. Begin at the lower end of the supported range, watch the first run, and increase gradually. Do not leave the first session unattended.

Useful options:

- `--matrix-size 4096`: square matrix size for both workloads; the hard range is 256–8192
- `--precision fp32|fp16`: tensor workload arithmetic type. The CUDA workload always uses strict FP32; tensor FP32 enables TF32 tensor math.
- `--cooldown-temperature 45`: require this temperature or lower before each test; values above 50 °C are rejected
- `--cooldown-timeout 600`: maximum seconds to wait for cooling
- `--output-dir PATH`: destination for run metadata, CSV telemetry, JSONL events, and workload output

Every test point gets its own directory. `telemetry.csv` contains timestamp, temperature, power draw/limit, clocks, utilization, memory, fan, and performance-state readings. `events.jsonl` records control actions and safety events. `workload.json` contains throughput and correctness results. `manifest.json` describes the whole run.

If the controller exits abnormally, verify the current limit immediately:

```bash
nvidia-smi --query-gpu=index,name,power.limit,power.default_limit --format=csv
```

The driver normally resets power settings on reboot, but do not rely on that as the primary restoration mechanism.

### State of this rig when the project was created

On 2026-08-17, this host reported an NVIDIA RTX PRO 6000 Blackwell Workstation Edition, driver 610.57.04, CUDA toolkit 13.3, a 150–600 W supported range, 600 W factory/current limit, and 29 °C idle temperature. The driver was already installed and loaded; only its `/dev/nvidia*` nodes were initially absent, and `nvidia-modprobe -u -c=0` restored them. Reinstalling the driver was therefore neither necessary nor performed.

This account does not have passwordless `sudo`. A live limit change will safely stop with an administrator-privilege message. An administrator can run the command in the previous section interactively; do not store a sudo password in this project or pass it on a command line.

## Test design

The two built-in workloads exercise distinct paths:

1. `cuda` uses cuBLAS strict/pedantic FP32 GEMM, repeatedly synchronizes the CUDA stream, and measures iterations and TFLOP/s.
2. `tensor` uses cuBLAS FP16 tensor operations, or TF32 tensor math when `--precision fp32` is selected.

Both verify finite results at intervals. The monitor runs independently, logs one safe sensor sample before the workload is allowed to start, and then queries real `nvidia-smi` sensors continuously. It terminates the child on the first telemetry failure, logging failure, GPU identity change, reported-limit change, or configured thermal ceiling. Sensor commands have a dedicated three-second timeout. A limit is tested only after the driver reports that it was applied.

## Non-overridable guardrails

- Test power: driver minimum through 90% of factory power, and never above the limit present at startup.
- Temperature: 75 °C default, 80 °C absolute software maximum, and always at least 10 °C below the live driver-reported maximum operating threshold.
- Monitoring: 0.2–1.0 second samples; missing telemetry, unavailable required sensors, logging failure, thermal throttling, hardware power braking, a stopped fan at 60 °C or above, or a changed requested/enforced limit causes a safe stop.
- Power enforcement: two consecutive readings above the requested cap by more than 5% or 5 W (whichever is larger) cause a safe stop. NVIDIA specifies power readings as accurate to ±5 W, so the floor avoids treating measurement tolerance as a fault.
- Idle state: no compute process, at most 10% GPU utilization, at most 100 W board power, and at most 50 °C across three samples before every test point.
- Bounds: 10–600 seconds per point, at most eight points, at most 1,800 total workload-seconds, and at least 100 MiB free for logs.
- Recovery: Ctrl-C, SIGTERM, sensor failure, workload failure, and controller exceptions all terminate the child before the original power limit is verified/restored.

NVIDIA rates this model for a maximum 600 W board power and documents that `nvidia-smi --power-limit` accepts only the driver-reported range. NVIDIA also exposes current temperature margin, thermal slowdown, shutdown, enforced-power, and hardware power-brake readings; this harness treats those as authoritative and stops well before hardware shutdown protection. See the [RTX PRO 6000 specifications](https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/) and [NVIDIA System Management Interface documentation](https://docs.nvidia.com/deploy/nvidia-smi/index.html).

Power limiting itself is a supported throttling mechanism and generally reduces thermal/electrical stress. The principal operational risks are unrelated cooling/power faults, choosing the wrong GPU, or losing control of a workload; the identity checks, watchdog, temperature cutoff, and unconditional restoration address those cases.

## Development checks

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q gpu_power_test.py workloads tests
```

The automated tests use only mock sensor data; they never alter a real GPU.
