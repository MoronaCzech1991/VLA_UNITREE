# Unitree G1 simulation and vision-language-action experiments

## Give the simulated G1 a command

Start the native MuJoCo viewer and its **VLA commands** window. Type a request, press **Enter** or click **Execute**. The second window shows the RGB image from the camera mounted on the G1 head. Both MuJoCo side panels and the telemetry overlay stay visible. The spectator camera can be moved independently.

![Command window showing the G1 head camera and a Portuguese command to approach the car](docs/images/g1-vla-console.png)

In Windows PowerShell, open Ubuntu:

```powershell
wsl -d Ubuntu-MuJoCo --cd ~
```

In Ubuntu, use the existing Python 3.12 environment. Install the model dependencies once:

```bash
cd ~/VLA_UNITREE && git fetch origin && git switch update-robot &&
git pull --ff-only origin update-robot && source .venv-vla/bin/activate &&
uv pip install 'transformers>=5.22,<5.23' 'safetensors>=0.4.3,<1' 'huggingface-hub>=1.31,<3'
```

Launch on the RTX 3060:

```bash
cd ~/VLA_UNITREE &&
env -u LIBGL_ALWAYS_SOFTWARE MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  .venv-vla/bin/python -u demo.py prompt --scene assembly-line --device cuda:0 \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1
```

Try **“Vá até o carro.”**, **“Pegue a caixa azul e segure.”**, **“Deliver the blue box only.”** or **“Entregue a caixa azul e monte a roda no carro branco.”** A new command replaces the active command in the current scene. **Pause** freezes the simulation. **Reset scene** puts the robot and objects back at their starting locations. These four requests describe the training tasks; other instructions and mid-task changes are experimental.

**What runs.** The controller uses the published SmolVLA vision and text encoders, a G1 motor adapter trained on simulated demonstrations, and Unitree’s pretrained recurrent leg decoder. The adapter chooses among learned movements using the instruction, live head-camera features and simulated odometry, joint and grasp feedback. Walking destinations and movement durations were fitted to demonstrations in this hall. Moving the car to a different bay is outside the training conditions. It generates 29 joint targets and two finger-closure targets at each simulated 20 ms control step. The leg decoder stabilizes the gait while tracking the adapter’s learned reference. The simulated hands and wheel hub use geometry-gated attachments. The runtime has no task-route interpreter, demonstration playback or scripted fallback. When the policy stops, the command window reports the measured box and wheel state.

**GPU and download.** The first launch downloads the pinned SmolVLA checkpoint (907 MB) plus tokenizer and configuration files. Later launches use the Hugging Face cache. The encoder parameters occupy about 1.13 GiB in FP32, with additional memory needed by PyTorch, MuJoCo Warp and the viewer. Head-camera policy inference and physics both use the selected CUDA device. [SmolVLA base weights](https://huggingface.co/lerobot/smolvla_base) · [Unitree walking policy](policies/unitree_g1/LICENSE)

**Validation.** In CPU MuJoCo using held-out seeds 42 and 73, the blue box started on opposite sides of the pickup bench. In both tests the full Portuguese instruction delivered it to dispatch and secured the wheel on the white car. The orange box stayed at pickup. The car-only and pick-and-hold commands were also tested independently on seed 42. The physical result was measured after the G1 released the wheel and stepped back. The laptop CUDA runtime has not been benchmarked.

**Reproduce the G1 motor adapter.** The offline teacher supplies action and movement labels. The six training seeds start at 120; each seed contains a complete assembly and a car-approach demonstration. Pickup and dispatch instructions reuse labeled prefixes. Train the adapter from the repository root:

```bash
python -m training.collect_motors --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 --output runs/g1-motors --device cuda:0
python -m training.embed_motors runs/g1-motors --device cuda:0
python -m training.fit_g1_adapter runs/g1-motors --output runs/g1-control.npz
```

Supply `--checkpoint runs/g1-control.npz` to `demo.py prompt` to test retrained weights. The bundled adapter is the default.

## Automotive assembly hall

The G1 delivers a blue parts box, then installs a wheel on the white car at station 04 of a six-bay assembly line in a 40 m × 18 m hall. The bays include body shells on carriers, wheel-fit and trim stations, overhead inspection lights, suspended air tools, parts carts and a marked logistics aisle.

![Installed wheel on the aisle-facing front hub of the white car with live MuJoCo telemetry](docs/images/wheel-installed.jpg)

![The G1 carrying a blue box toward dispatch in the native MuJoCo window with both side panels and live telemetry](docs/images/walking-delivery.jpg)

![View across the six-bay assembly hall and its line-side parts racks](docs/images/line-overview.jpg)

### Launch the scripted preview from Windows

In **Windows PowerShell**, open the project distribution:

```powershell
wsl -d Ubuntu-MuJoCo --cd ~
```

When the **Ubuntu** prompt appears, paste this block. It uses the existing Python environment and local G1 assets:

```bash
cd ~/VLA_UNITREE && git fetch origin && git switch update-robot &&
git pull --ff-only origin update-robot && source .venv-vla/bin/activate &&
env -u LIBGL_ALWAYS_SOFTWARE MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  python -u demo.py preview --scene assembly-line --device cuda:0 \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 --episodes 1
```

The native MuJoCo viewer opens with both side panels and live telemetry. Each episode runs the following sequence.

1. The G1 walks to the pickup bench, takes the blue box, carries it to dispatch and releases it. The orange box stays at pickup.
2. It walks to the loose wheel standing on the aisle floor beside the parts cart. It takes the upper rim with both hands, lifts the wheel and carries it to station 04.
3. It aligns the wheel with the white car’s aisle-facing front hub, seats it, opens its fingers and steps back. Success requires the wheel to stay secured after release, the blue box to stay at dispatch and the orange box to stay at pickup.

The camera follows the G1 by default and switches to a close view of the installed wheel at the end. Use **]** to cycle through fixed views or **Esc** for free orbit. The window stays open for inspection. The overlay and the CSV under `runs/` show the current stage, object positions and whether the hub fastener is open or secured.

**How the preview is controlled.** Unitree’s pretrained recurrent walking policy, `motion.pt`, commands twelve leg joints at 50 Hz. The CUDA launch runs the policy and MuJoCo Warp physics on the GPU. A scripted task controller locates the blue box in the RGB image, navigates to the known wheel staging area and hub, and uses arm inverse kinematics and assisted grasps. A simulated fastener holds the aligned wheel after release. In this preview the task sequence is scripted. For learned whole-body control, launch the command window with the `prompt` command above. [Unitree policy and configuration](https://github.com/unitreerobotics/unitree_rl_gym/tree/276801e46c5d433564f24658bac64f254b7d2d4b/deploy) · [Bundled policy license](policies/unitree_g1/LICENSE)

For fixed-base demonstration recording or trained SmolVLA inference, add `--scene assembly-line` to the existing `demo.py collect` or `demo.py run` commands below. Use a fresh dataset path for factory recordings. An existing checkpoint may need additional training on factory images. The `workstation` scene is the default when you omit `--scene`.

## Original workstation

![Unitree G1 beside the output bench in MuJoCo, with a completed box transfer and live CUDA telemetry](docs/images/g1-mujoco-workstation.png)

*MuJoCo workstation in `collect` mode after a successful box transfer. The overlay shows CUDA physics, the task instruction, and the recorded demonstration count.*

| Workflow | Controller | Task and viewer |
| --- | --- | --- |
| Assembly hall, `prompt` | SmolVLA encoders and learned G1 whole-body motor head | Free-text control in a native command window with live onboard RGB |
| Assembly hall, `preview` | Unitree G1 recurrent leg policy plus task controller | Deliver the blue box, then pick up and fit the wheel on the white car, native GUI with telemetry |
| MuJoCo workstation, `collect` | Scripted demonstration teacher | Fixed-base G1 transfers boxes, native MuJoCo GUI and live telemetry |
| MuJoCo workstation, `run` | Fine-tuned SmolVLA | Fixed-base box transfer, native MuJoCo GUI |
| MuJoCo SONIC rollout | Pretrained pi0.5 plus SONIC | Whole-body walking, live Rerun viewer in the Windows browser |
| Isaac Lab Arena | Pretrained GR00T N1.6 plus whole-body control | Walk, pick up a box with both hands, carry it and place it, Isaac Sim GUI |

## Quick start on Ubuntu-MuJoCo

From an existing checkout with the Python environment and Menagerie assets installed:

```bash
cd ~/VLA_UNITREE && git pull --ff-only && source .venv-vla/bin/activate &&
env -u LIBGL_ALWAYS_SOFTWARE MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  python -u demo.py collect --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 \
  --device cuda:0 --episodes 1 --dataset "runs/g1-preview-$(date +%s)"
```

This is the local smoke test for the GUI and CUDA physics. The scripted teacher drives this run. For VLA inference, use one of the trained checkpoint workflows below.

## Pretrained whole-body VLA in MuJoCo

The published [nepyope/sonic_walk](https://huggingface.co/nepyope/sonic_walk) pi0.5 checkpoint controls walking. It uses the head camera and the SONIC whole-body decoder. The published weights are about 16.6 GB in float32, which exceeds the RTX 3060 Laptop GPU's 6 GB of VRAM. No compatible smaller walking checkpoint is included or validated.

Set up the [LeRobot G1 environment](https://huggingface.co/docs/lerobot/en/unitree_g1#part-1-getting-started) with Python 3.12, Unitree SDK2 Python, Cyclone DDS and the simulator dependencies. The [Unitree SDK instructions](https://github.com/unitreerobotics/unitree_sdk2_python) cover building Cyclone DDS 0.10.x if no compatible wheel is available.

```bash
source .venv-vla/bin/activate
uv pip install "lerobot[unitree-g1,pi,core-scripts]==0.7.0" mujoco loguru msgpack msgpack-numpy
python -c 'import torch, unitree_sdk2py; from lerobot.robots.unitree_g1.controllers.sonic_whole_body import SonicWholeBodyController; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

On a workstation with sufficient VRAM and disk space, download the checkpoint explicitly, then launch with its local path:

```bash
hf download nepyope/sonic_walk --local-dir runs/sonic-walk
python -u run_sonic_vla.py --device cuda --checkpoint runs/sonic-walk
```

Open the printed Rerun URL in Edge or Chrome. The launcher requires a local policy directory before it starts a viewer or rollout. Other runtime assets may still download. The native viewer is available with `--viewer native`; the browser viewer avoids the native WSL `R32Float` graphics error.

## WSL storage recovery

If both Git and the model cache report `Read-only file system` or `Input/output error`, stop the rollout and use PowerShell to check Windows disk space. Back up the distribution's VHDX before filesystem repair. Follow the [Microsoft WSL disk recovery guide](https://learn.microsoft.com/en-us/windows/wsl/disk-space) and verify the target device before running `e2fsck`. After rebooting WSL, verify writes and run the local GUI smoke test above. A rollout message saying it returned a model without pretrained weights indicates a failed checkpoint load, even if a later line says the policy loaded.

## Whole-body humanoid VLA with NVIDIA GR00T

For a walking humanoid demo, use the official Isaac Lab Arena **G1 Loco-Manipulation Box Pick and Place** scenario. The G1 walks to the shelf, picks up the box with both hands, and deposits it in the output bin. This uses the published GR00T N1.6 checkpoint and the Arena whole-body controller in the Galileo Lab scene. The checkpoint is adapted to that scene and embodiment.

1. Install [Isaac Lab Arena](https://isaac-sim.github.io/IsaacLab-Arena/release/0.3.1/) on a compatible GPU workstation. Check the [Isaac Sim system requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) before installing.
2. Follow the [official evaluation setup](https://isaac-sim.github.io/IsaacLab-Arena/release/0.3.1/pages/example_workflows/locomanipulation/step_5_evaluation.html) to download the pretrained checkpoint and start the GR00T policy server. The checkpoint is [GN1x-Tuned-Arena-G1-Loco-Manipulation](https://huggingface.co/nvidia/GN1x-Tuned-Arena-G1-Loco-Manipulation), revision `gn1_6`.
3. Use the Arena evaluation environment to launch the demo with cameras and the Kit GUI. Point the command at your actual checkouts:

```bash
python /path/to/VLA_UNITREE/run_humanoid_vla.py --arena /path/to/IsaacLab-Arena
```

The launcher uses the same pretrained policy configuration as the NVIDIA tutorial. It requires the separately installed Arena runtime and a running GR00T server. The MuJoCo workstation below remains available for local collection and telemetry.

## Watch live telemetry

The viewer shows the operating mode, physics device, episode, stage, instruction, saved demonstrations, and box positions. A timestamped CSV under `runs/telemetry-*.csv` is written throughout each session. The reported XYZ positions are simulator telemetry and are not passed into SmolVLA during inference. The demonstration dataset is saved separately under the path set with `--dataset`.

## Who controls the robot?

In `run` mode, a trained **SmolVLA checkpoint** receives the RGB camera image, robot joint state, and complete text instruction. Its action commands set 15 G1 joint targets and the two simulated gripper commands. The simulator applies limits, checks whether the commanded gripper is near a box, and simulates the release. The model chooses which box to approach, which hand to use, and when to close and open the gripper.

`collect` mode uses a scripted teacher solely to record demonstrations for training. The teacher does not run during policy inference. The G1 uses the Menagerie model with articulated fingers. Each grip command flexes the thumb, index, and middle fingers progressively. The robot has a fixed base and an assisted grasp. Finger motion is visual and does not model the contact forces needed to hold the box. A trained G1 checkpoint is required and is not included.

## Install in Ubuntu-MuJoCo

```bash
cd ~/VLA_UNITREE
git pull --ff-only
uv venv --python 3.12 .venv-vla
source .venv-vla/bin/activate
uv pip install -r requirements.txt "lerobot[smolvla,training]==0.7.0"
unset LIBGL_ALWAYS_SOFTWARE
export GALLIUM_DRIVER=d3d12
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
```

Use a separate Python 3.12 environment. LeRobot 0.7.0 resolves to NumPy 2.2.6, which supports Python through 3.13. The original MuJoCo environment can remain on Python 3.14. For a new setup, clone this repository and run the same installation commands. Get the robot assets from the [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1). The examples below assume the assets, including `g1_with_hands.xml`, are already present in your original MuJoCo directory.

## 1. Collect visible training demonstrations

```bash
python demo.py collect \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 \
  --device cuda:0 --episodes 60 --dataset runs/g1-boxes
```

Collection alternates blue and brown instructions. Demonstrations approach the box slowly, close the fingers at pickup, lift before carrying, and lower the box onto the output bench before reopening the fingers. Use a new dataset path when recollecting after a motion update. The visible teacher saves successful episodes as a local LeRobot dataset. Each frame records camera RGB, robot state, the complete task instruction, and joint and gripper actions. Close the viewer to stop collection early and save completed episodes.

## 2. Fine-tune SmolVLA on the G1 action space

```bash
lerobot-train \
  --policy.path=lerobot/smolvla_base \
  --policy.input_features='{"observation.images.camera1":{"type":"VISUAL","shape":[3,240,320]},"observation.state":{"type":"STATE","shape":[17]}}' \
  --policy.push_to_hub=false --policy.device=cuda \
  --dataset.repo_id=local/g1-boxes --dataset.root=runs/g1-boxes \
  --batch_size=1 --steps=10000 --output_dir=runs/g1-smolvla
```

This is a starting configuration. Training and inference memory requirements need to be checked on the target GPU. If training exceeds available VRAM, train on a larger GPU and copy the resulting checkpoint to the PC. See the [SmolVLA fine-tuning guide](https://huggingface.co/docs/lerobot/main/smolvla).

## 3. Watch SmolVLA control the robot

```bash
MUJOCO_GL=egl python demo.py run \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 \
  --checkpoint runs/g1-smolvla/checkpoints/last/pretrained_model \
  --device cuda:0 --policy-device cuda --seed 73 \
  --instruction "Pick up the blue box and place it on the output bench."
```

Change `blue` to `brown` to test the other condition. Use seeds distinct from collection for evaluation. The terminal reports which box reached the output after the episode. The simulation remains visible until you close the window.
