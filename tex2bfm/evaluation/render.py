"""Decode the execution model's transition R and show synchronized playbacks."""

import numpy as np


def decode_transitions(builder, reference, initial_qpos, initial_qvel):
    """Invert ReferenceCollator's post-step pose / incoming velocity convention."""
    reference = np.asarray(reference, dtype=np.float64)
    if reference.ndim != 2 or reference.shape[1] != builder.schema.r_gen_dim or not len(reference):
        raise ValueError("Expected at least one transition in the rollout reference")
    qpos0 = np.asarray(initial_qpos, dtype=np.float64)
    qvel0 = np.asarray(initial_qvel, dtype=np.float64)
    start = builder.build(np.stack((qpos0, qpos0)), np.stack((qvel0, qvel0)))
    frames = np.concatenate((start.r_gen[:1], reference))
    planar = builder.schema.r_gen_slice("root_planar_velocity")
    # Decoder integrates forward velocity at frame t to get world XY at t+1.
    frames[:-1, planar] = reference[:, planar]
    qpos, qvel = builder.decode(frames, start.anchor)
    qpos[0], qvel[0] = qpos0, qvel0
    return qpos, qvel


def render_comparison(builder, tracks, *, stride=2, width=384, height=320, follow_each=False):
    """Render synchronized playbacks, following the first track or each pelvis separately."""
    from PIL import Image, ImageDraw

    if not tracks or stride < 1:
        raise ValueError("Provide tracks and a positive frame stride")
    mujoco = builder.mujoco
    model = builder.model
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance, camera.azimuth, camera.elevation = 4.5, 135.0, -15.0
    root = builder.schema.root_joint.qpos_start
    camera_track = next(iter(tracks.values()))[0]
    frames = []
    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for t in range(0, max(len(qpos) for qpos, _ in tracks.values()), stride):
            target = camera_track[min(t, len(camera_track) - 1)]
            camera.lookat[:] = (target[root], target[root + 1], 0.95)
            image = Image.new("RGB", (width * len(tracks), height + 28), "#171717")
            labels = ImageDraw.Draw(image)
            for column, (name, (qpos, qvel)) in enumerate(tracks.items()):
                index = min(t, len(qpos) - 1)
                if follow_each:
                    camera.lookat[:2] = qpos[index, root:root + 2]
                data.qpos[:], data.qvel[:] = qpos[index], qvel[index]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                image.paste(Image.fromarray(renderer.render()), (column * width, 28))
                label = name if t < len(qpos) else f"{name} (ended)"
                labels.text((column * width + 8, 8), label, fill="white")
            frames.append(np.asarray(image))
    finally:
        renderer.close()
    return frames
