# Unitree G1 simulation and vision-language-action experiments

The factory simulation uses a Volkswagen livery on the Unitree G1 model. A blue and silver VW badge sits above the chest lettering, and the back carries the Volkswagen wordmark.

![Front and back of the simulated G1, showing the Volkswagen chest badge and wordmarks, rendered in the assembly hall](docs/images/volkswagen-g1.jpg)

## Wheel-fitting presentation for Volkswagen

Digiteq Automotive’s 1-minute 44-second film follows the G1 from its search for a loose wheel to the moment it releases the wheel on the SUV’s front hub. At 00:15, the factory view and the G1’s head camera show the search side by side.

[Download the presentation (MP4, 1080p)](docs/videos/Digiteq_Automotive_Volkswagen_Wheel_Fitting.mp4?raw=true)

## Give the simulated G1 a command

Start the native MuJoCo viewer and its **VLA commands** window. Type a request in English or choose an example from the editable command field. Press **Enter** or click **Execute**. The second window shows the RGB image from the camera mounted on the G1 head. Both MuJoCo side panels and the telemetry overlay stay visible. The spectator camera can be moved independently. [Robot command list](#robot-commands)

![Command window showing the G1 head camera and two color swatches and an English command to deliver a box](docs/images/g1-vla-console.png)

In Windows PowerShell, open Ubuntu:

```powershell
wsl -d Ubuntu-MuJoCo --cd ~
```

In Ubuntu, use the existing Python 3.12 environment. Install the model dependencies once:

```bash
cd ~/VLA_UNITREE && git pull --ff-only && source .venv-vla/bin/activate &&
uv pip install 'Pillow>=9' 'py3langid>=0.3,<0.4' 'transformers>=5.22,<5.23' 'safetensors>=0.4.3,<1' 'huggingface-hub>=1.31,<3'
```

Launch on the RTX 3060:

```bash
cd ~/VLA_UNITREE &&
env -u LIBGL_ALWAYS_SOFTWARE MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA \
  .venv-vla/bin/python -u demo.py prompt --scene assembly-line --device cuda:0 \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1
```

### Robot commands

Type one instruction in English in the **VLA commands** window. For box tasks, replace `blue` with a color shown under the head camera. Click a color button to copy its name. Multiword names such as `sky blue` also work.

| Task | Command to type | What the G1 does |
| --- | --- | --- |
| Walk to the boxes | `Walk to the pickup bench.` | Uses the head camera to find an occupied pickup stand, walks within reach and waits. |
| Walk to the car | `Walk to the white SUV.` | Walks to the wheel-fitting station and waits. |
| Pick up a box | `Pick up the blue box.` | Searches the aisle, confirms the requested color in the head camera, approaches and lifts the matching box. |
| Deliver a box | `Deliver the blue box to dispatch.` | Picks it up and places it on the output bench. If already holding it, use `Put it on the output bench.` |
| Find the wheel | `Find the wheel.` | Searches with the head camera and waits after spotting the loose wheel. A green cross marks the detection in the camera window. |
| Pick up the wheel | `Pick up the wheel.` | Finds the loose wheel, lifts it with both hands and holds it. |
| Install the wheel | `Find the wheel and mount it on the car.` | Takes the wheel to the white SUV and fits it to the front axle. If already holding it, use `Mount it on the front axle.` |
| Deliver a box and install the wheel | `Deliver the blue box, then fit the wheel on the white car.` | Delivers the requested box first, then finds and mounts the wheel. If already holding the box, use `Deliver it then install the wheel.` |
| Hold position | `Wait here.` or `Stop.` | Stops the current task and balances in place, keeping its grip. Physics continues to run. |

After a task, the G1 waits for your next instruction in the same scene. To try the combined task with a blue box and a wheel that starts outside the head-camera view, append `--box-colors blue orange --seed 42` to the launch command. [More English phrasings](training/prompts.py)

**Window controls**

- **Execute** or **Enter** sends the instruction in the text field.
- **Pause** freezes the simulation. Send a new instruction to resume.
- **Reset scene** starts a fresh episode and moves the wheel to a new floor position. It moves both loaded kitting stands to independently sampled positions in the aisle. Paints also change unless you supplied two color names with `--box-colors`. A fixed `--seed` reproduces the sequence of layouts.

**Box search.** Each scene samples two distinct paints and shows their nearest English names in the command window. The loaded stands can be several meters apart or start behind the robot. They have clear approaches from the inspection aisle. The G1 scans with its own RGB and depth camera. The depth image gives the positions of small raised surfaces on a stand. A trained patch reader estimates each surface’s paint under the hall lights and scores whether the patch looks like a box. A green cross shows a matching observation. After three consistent observations, the G1 approaches while keeping the workpiece in view. For the final side-on reach it uses the most recent close-range measurement. An unsuccessful survey ends with an English status message and the session stays open for a new instruction. The detector is calibrated to boxes resting on this type of kitting stand.

**Wheel search.** A convolutional network predicts the loose wheel’s image center and confidence. The search policy turns the G1 and can move into the open aisle after an unsuccessful sweep. It confirms detections across frames. The camera calibration and visible tire outline refine the position for the two-handed pickup. The controller reads the G1’s RGB image, odometry and grasp state. The simulator supplies wheel locations and masks for offline training and scoring. Wheel orientation is upright and the mounting station stays fixed.

![G1 head camera before the wheel enters the image and after the detector locates the loose tire](docs/images/wheel-search.jpg)

The window displays the current movement and the measured outcome of each task. The MuJoCo overlay and CSV report simulation speed relative to wall time and the duration in milliseconds of the latest policy tick. Tick timing includes perception when an image is due. It excludes drawing the camera image and advancing physics. During blind search, the small wheel detector reads the camera at 10 Hz while the gait controller runs at 50 Hz of simulation time. An unrecognized request displays examples and leaves the G1 holding position. The supported tasks are specific to this workcell.

### Who controls the G1?

The pretrained SmolVLA encoders process English and the head camera. The box adjective is also encoded as an RGB query. The G1 adapter chooses its next learned movement and issues joint targets for the arms and waist, closures for both hands and steering references for Unitree’s pretrained neural leg controller. The RGB-D box reader compares visible paint with the English color query. The selected pickup is aligned to the observed workpiece position. The approach direction determines which hand executes the learned grasp. The policy receives camera measurements and robot odometry. Simulator object IDs and box coordinates are reserved for training labels, grasp physics and operator telemetry. A command head trained on English paraphrases and simulated demonstrations conditions the movement selection on the request, the last movement and the current grasp. Travel can extend when a new request starts farther away. The recurrent leg policy maintains balance between requests.

Each box is a 0.6 kg simulated free body. When a VLA-commanded hand closes at its surface, a compliant MuJoCo constraint transmits the load. Opening the hand releases it. The wheel still uses two-hand grasp assistance and an alignment-triggered hub fastener. These mechanics simplify finger contact and installation. The live viewer and telemetry report the final physical state.

**GPU and download.** The first launch downloads the pinned SmolVLA checkpoint (907 MB) plus tokenizer and configuration files. Later launches use the Hugging Face cache. Encoder parameters occupy about 1.13 GiB in FP32, with additional memory for PyTorch, MuJoCo Warp and the viewer. The launch command uses CUDA for policy inference and physics. The RTX 3060 laptop has not been benchmarked with this checkpoint. [SmolVLA base weights](https://huggingface.co/lerobot/smolvla_base) · [Unitree walking policy](policies/unitree_g1/LICENSE)

### Train the robot for these tasks

In the activated Ubuntu environment, from the repository root:

```bash
export MUJOCO_GL=egl GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA
unset LIBGL_ALWAYS_SOFTWARE
bash training/train_colors.sh
```

The script opens the GUI while collecting simulated demonstrations and fitting the camera colors. It runs these five steps:

1. Record six seeds of whole-body joint targets, robot states and onboard RGB. The offline expert demonstrates an assembly and a car approach for each seed. The lift and delivery portions also supply shorter task examples.
2. Embed the English instructions and camera frames with frozen SmolVLA weights.
3. Fit the G1 movement decision, steering and motor outputs from those examples. The arm and hand targets come from the simulated expert. Unitree supplies the pretrained leg controller.
4. Fit the original fixed-bench visual pickup head using 640 randomized RGB frames over 20 additional simulated placements. Only training uses object masks as labels. At runtime the color head reads the image from the G1 camera. When the paint estimate is uncertain, it checks the observed pixels against lit and shaded samples learned in this workcell.
5. Fit the English command classifier and the task-conditioned movement transitions from the recorded stages. The training set includes independent wheel pickup, wheel fitting and continuation with a held box.

For the mobile kitting stands, train the RGB-D box reader separately. This command opens the native viewer and labels rendered observations from randomized poses and paint colors:

```bash
python -m training.fit_box_search --device cuda:0 --count 850 \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 \
  --output runs/g1-color-training/box-search.npz
```

Add `--box-checkpoint runs/g1-color-training/box-search.npz` to the launch or evaluation command to use that reader.

The bundled policy is ready to run. To use your own trained checkpoint, append `--checkpoint runs/g1-color-training/control.npz --command-checkpoint runs/g1-color-training/commands.npz` to the launch command. To measure it on held-out placements with the GUI open, run:

```bash
python -m training.evaluate_colors --device cuda:0 \
  --assets ~/mujoco-demo/mujoco_menagerie/unitree_g1 \
  --checkpoint runs/g1-color-training/control.npz \
  --command-checkpoint runs/g1-color-training/commands.npz
python -m training.evaluate_commands --device cuda:0 --command-checkpoint runs/g1-color-training/commands.npz
```

The mobile-stand evaluation repeats the same placements with different English instructions, tests black, white, multiword names and randomly sampled shades, and requests an absent color. A pickup passes only if the requested box rises over 2 cm, the other box moves less than 1 cm, the G1 stays upright and the target remains in the hand when the policy stops.

In the mobile-stand layout, seed 42 placed the blue box behind the robot and the red box in front. With the native viewer open on CPU, the G1 located and lifted the blue box 8.4 cm. Repeating the same layout with a red-box request lifted the red box 2.4 cm. The other box moved less than 1 cm in both runs. Reproduce the two requests with `--seed 42 --box-colors blue red`.

In the previous fixed-bench layout, the bundled checkpoint passed 12 of 12 trials with the native viewer open on CPU. It lifted the requested box in ten runs (3.9–5.7 cm) and left both boxes at rest in two runs where the requested color was absent. One pair of trials asked for brown from the same camera placement with a brown box present and then with a red box in its place.

The live command head passed all 13 held-out English phrasing checks. In a continuous GUI test of the randomized scene, the G1 found a wheel that started outside its view, lifted it on the next request, fastened it to the white SUV on the third and waited for another instruction. In a separate test with the loose wheel removed from the aisle, the G1 finished searching, reported it could not see a wheel and left the mounted wheels in place.

In an earlier test of the fixed wheel placement, the instruction **“Deliver the turquoise box, then fit the wheel on the white car.”** sent the turquoise box to dispatch and secured the wheel at station 04. The coral box stayed on its pickup bench.

### Train and evaluate wheel search

From the same Python environment, collect training and validation frames with different seeds. Both collections open the native viewer.

```bash
assets=~/mujoco-demo/mujoco_menagerie/unitree_g1
mkdir -p runs/wheel-training
python -m training.collect_wheel_views --assets "$assets" --seed 711 --count 1200 --output runs/wheel-training/train.npz
python -m training.collect_wheel_views --assets "$assets" --seed 1603 --count 240 --output runs/wheel-training/validation.npz
python -m training.fit_wheel_search --device cuda:0 --train runs/wheel-training/train.npz --validation runs/wheel-training/validation.npz --output runs/wheel-training/wheel-search.npz
python -m training.evaluate_wheel --assets "$assets" --device cuda:0 --wheel-checkpoint runs/wheel-training/wheel-search.npz
```

Append `--wheel-checkpoint runs/wheel-training/wheel-search.npz` to the normal `demo.py prompt` command to use your trained weights. With no override, it loads the bundled detector, exploration head and approach head. The evaluation checks initial visibility, search rotation, position error, grasp and lift. Add `--benchmark-scan` to separately measure the time spent on wheel vision on your own GPU. Add `--seeds 4 --move-after-detection` to move the wheel to the other side of the aisle after the first detection and check whether the G1 finds it again.

The detector trained on 1,200 simulated RGB images and used 240 separate views for checkpoint selection. On 240 further images from the updated hall, it located the wheel within four pixels in 149 of 154 visible views, with one detection in 86 views without a visible loose wheel. On 72 accepted close-range views, rim refinement reduced the median floor-position error from 3.9 cm to 2.0 cm. These figures measure this hall, its lighting and its upright tire.

With native MuJoCo physics and both GUI panels open on CPU, the G1 lifted the wheel at six different placements (seeds 42, 73, 4, 2, 45 and 157). The estimated centers were within 0.8–2.0 cm of their measured positions. It turned 90° and 73° to find the two wheels that started outside its head camera. In the relocation test, the wheel moved 3.8 m after first detection. The G1 searched again, turned 99°, estimated the new center within 1.0 cm and lifted the tire to a center height of 0.725 m.

On a CPU benchmark using the initial camera frame from seed 42, ten detector observations took 33 ms. Adding five full-encoder passes to the same observations took 325 ms in total. Both measurements exclude camera rendering, physics and motor control. They compare one simulated second of blind-search perception. The benchmark reports timings for the device you select.

## Automotive assembly hall

The G1 works beside station 04 of a six-bay SUV assembly line in a 40 m × 18 m hall. The operator can send it to the pickup bench, dispatch a selected box or fit a wheel to the white SUV. The bays include body shells on carriers, wheel-fit and trim stations, overhead inspection lights, suspended air tools, parts carts and a marked logistics aisle.

The wheel at floor level has a grooved tire and split-spoke alloy rim. At station 04 the exposed rotor, caliper and five studs show where it fits. The three-row SUVs have a curved panoramic roof, tinted transparent windows, three rows of seats, a steering wheel, an interior mirror, recessed bumper vents and a wide grille. The fenders meet the front fascia at a shared edge to keep the paint clear of the chrome and lamp trim. The unfinished vehicles expose their brake hubs for wheel fitting. Select the **wheel_staging**, **wheel_fit_view** or **trim_inspection** camera in the native viewer to inspect them up close. The G1 continues to see through its head camera while you change views.

![A long-roof silver-blue SUV seen from the inspection bay in MuJoCo](docs/images/trim-inspection.jpg)

![The loose wheel near the parts cart, the exposed brake on the white car and the finished trim on the next vehicle](docs/images/assembly-details.jpg)

![Installed wheel on the aisle-facing front hub of the white car with live MuJoCo telemetry](docs/images/wheel-installed.jpg)

![The G1 carrying the turquoise box toward dispatch in the native MuJoCo window with both side panels and live telemetry](docs/images/walking-delivery.jpg)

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
