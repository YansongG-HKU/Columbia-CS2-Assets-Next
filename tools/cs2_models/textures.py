"""Handle PNGs as game data, including alpha. Keep binding checks available without imaging libraries."""

import numpy as np
from PIL import Image
from pack import require, sha
from texture_bindings import ROLE as ROLE, ROLES as ROLES, bindings as bindings


def png_profile(path):
    role = ROLE.fullmatch(path.name)[3]
    with path.open("rb") as fp:
        header = fp.read(29)
    require(header.startswith(b"\x89PNG\r\n\x1a\n") and header[12:16] == b"IHDR", path)
    require(header[24] == 8 and header[25] in (2, 6), f"Unsupported PNG depth or type {path.name}")
    with Image.open(path) as image:
        require(image.format == "PNG" and getattr(image, "n_frames", 1) == 1, path)
        w, h = image.size
        require(
            w == h and w in (32, 64, 128, 256, 512, 1024, 2048, 4096), f"Non-standard dimensions {image.size}"
        )
        image.verify()
    with Image.open(path) as image:
        image.load()
        require(image.mode in ("RGB", "RGBA"), image.mode)
        item = {"side": w, "mode": image.mode, "role": role, "range": image.getextrema(), "flags": []}
        flags = item["flags"]
        if w < 512:
            flags.append("below_512")
        if role in ("MaskMap", "ControlMask") and image.mode != "RGBA":
            flags.append("no_alpha")
        if role == "MaskMap" and item["range"][2][1]:
            flags.append("mask_blue")
        if role in ("ControlMask", "Normal", "Emissive", "BaseColor"):
            count = mixed = 0
            for y in range(0, w, 128):
                a = np.asarray(image.crop((0, y, w, min(y + 128, w))))
                if role == "ControlMask":
                    rgb = a[:, :, :3]
                    count += int(np.count_nonzero(np.count_nonzero(rgb, axis=2) > 1))
                    mixed += int(np.count_nonzero(np.count_nonzero(rgb > 15, axis=2) > 1))
                elif role == "Normal":
                    count += int(np.count_nonzero(a[:, :, 2] < 128))
                elif role == "Emissive":
                    count += int(np.count_nonzero(a[:, :, :3].any(axis=2)))
                elif a.shape[2] == 4:
                    count += int(np.count_nonzero(a[:, :, 3] < 128))
            key = {
                "ControlMask": "multi_mask",
                "Normal": "negative_z",
                "Emissive": "lit",
                "BaseColor": "clipped",
            }[role]
            item[key] = count
            if role == "ControlMask":
                item["multi_mask_gt15"] = mixed
            if count and role in ("ControlMask", "Normal"):
                flags.append(key)
    return item


def exclusive(array):
    """Keep the strongest paint channel in a conflict, tie order R, G, B."""
    rgb = array[:, :, :3]
    overlap = np.count_nonzero(rgb, axis=-1) > 1
    colors = rgb[overlap]
    clean = np.zeros_like(colors)
    index = np.arange(len(clean)), np.argmax(colors, axis=1)
    clean[index] = colors[index]
    rgb[overlap] = clean
    return int(overlap.sum())


def downsample(image, role):
    """2x/4x role-aware filtering. Alpha never multiplies packed material channels."""
    size = image.width
    require(image.height == size and size in (2048, 4096), "Unexpected far dimensions")
    n = size // 1024
    bands = len(image.getbands())
    output = np.empty((1024, 1024, bands), np.uint8)
    for start in range(0, 1024, 32):
        data = np.asarray(image.crop((0, n * start, size, n * (start + 32))), np.float32) / 255

        def average(values):
            return values.reshape(32, n, 1024, n, -1).mean(axis=(1, 3))

        result = average(data)
        if role == "Normal":
            summed = average(data[:, :, :3] * 2 - 1)
            norm = np.linalg.norm(summed, axis=-1, keepdims=True)
            xyz = summed / np.maximum(norm, 1e-8)
            xyz[norm[:, :, 0] < 0.01] = (0, 0, 1)
            result[:, :, :3] = xyz * 0.5 + 0.5
        if role in ("BaseColor", "Emissive"):
            rgb = data[:, :, :3]
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            if bands == 4 and role == "BaseColor":
                alpha = result[:, :, 3:]
                linear = np.where(
                    alpha > 0, average(linear * data[:, :, 3:]) / np.maximum(alpha, 1e-8), average(linear)
                )
            else:
                linear = average(linear)
            result[:, :, :3] = np.where(
                linear <= 0.0031308, linear * 12.92, 1.055 * linear ** (1 / 2.4) - 0.055
            )
        part = np.rint(result * 255).clip(0, 255).astype(np.uint8)
        if role == "ControlMask":
            exclusive(part)
        output[start : start + 32] = part
    return Image.fromarray(output)


def forward_normals(image):
    """Repair only invalid tangent-space normals in the staged copy.

    Keep XY for a negative-Z texel, reconstruct sqrt(1 - x*x - y*y)
    and preserve authored alpha. Small XY overshoots are 8-bit rounding.
    Larger overshoots get a radial clip before reconstructing Z. Pure black
    padding uses the neutral vector. No assumption about green-channel sign.
    """
    pixels = np.array(image)
    stats = dict(black=0, negative=0, radial_clip=0)
    for start in range(0, len(pixels), 128):
        region = pixels[start : start + 128, :, :3]
        invalid = region[:, :, 2] < 128
        if not invalid.any():
            continue
        bad = region[invalid]
        blank = (bad == 0).all(1)
        bad[blank] = [128, 128, 255]
        xy = bad[:, :2].astype(np.float64) / 127.5 - 1.0
        length2 = (xy**2).sum(1)
        clip = length2 > 1.012
        if clip.any():
            unit = xy[clip] / np.sqrt(length2[clip, None])
            bad[clip, :2] = np.rint(127.5 * (1.0 + unit)).clip(0, 255).astype(np.uint8)
        bad[:, 2] = np.rint(127.5 * (1.0 + np.sqrt(np.maximum(1.0 - length2, 0.0)))).astype(np.uint8)
        require((bad[:, 2] >= 128).all(), "Backward normal survived")
        length = np.linalg.norm(bad.astype(np.float64) / 127.5 - 1.0, axis=1)
        require(np.max(np.abs(length - 1.0)) < 0.008, "Reconstructed normal length")
        region[invalid] = bad
        stats["black"] += int(blank.sum())
        stats["negative"] += int((~blank).sum())
        stats["radial_clip"] += int(clip.sum())
    require(stats["black"] < pixels.shape[0] * pixels.shape[1], "All-black normal map needs source review")
    return Image.fromarray(pixels), stats


def stage_png(src, dest, before, far=False, palette=None, logical=None, rail=None):
    """Treat small swatches, over-budget far maps and invalid data channels separately."""
    changes = []
    role = before["role"]
    if "no_alpha" in before["flags"] and role == "MaskMap":
        raise ValueError(f"Unrecoverable missing glossiness: {src.name}")
    with Image.open(src) as image:
        image.load()
        if "negative_z" in before["flags"]:
            image, repair = forward_normals(image)
            require(repair["black"] + repair["negative"] == before["negative_z"], "Normal input drift")
            if repair["black"]:
                changes.append("neutralize_black_normal_padding")
            if repair["negative"]:
                changes.append("reconstruct_forward_normal_z")
            if repair["radial_clip"]:
                changes.append("clip_invalid_normal_xy")
        if "mask_blue" in before["flags"]:
            r, g, b, a = image.split()
            image = Image.merge("RGBA", (r, g, Image.new("L", image.size, 0), a))
            changes.append("clear_unused_blue")
        if "no_alpha" in before["flags"] and role == "ControlMask":
            image = image.copy()
            image.putalpha(0)
            changes.append("no_authored_snow_removal")
        if "multi_mask" in before["flags"]:
            pixels = np.array(image)
            count = exclusive(pixels)
            require(count == before["multi_mask"], "Color mask conflict count drift")
            changes.append("retain_strongest_paint_channel")
            image = Image.fromarray(pixels)
        if far and before["side"] > 1024:
            image = downsample(image, role)
            changes.append("filter_far_to_1024")
        if before["side"] < 512:
            image = image.resize((512, 512), Image.Resampling.NEAREST)
            changes.append("replicate_native_texels_to_512")
        if palette is not None:
            image, painted = palette.paint(image, role, logical)
            if painted:
                changes.append("reserve_swatch_tiles")
        if rail:
            from railings import paint, PREFIX

            require(palette is None and (not far or rail == "ramp"), "Unexpected rail atlas")
            image = paint(image, role, rail)
            changes.append(PREFIX + rail)
        if changes:
            import io

            stream = io.BytesIO()
            image.save(stream, format="PNG", compress_level=6)
            result = stream.getvalue()
        else:
            result = src.read_bytes()
    write_once(dest, result)
    after = png_profile(dest) if changes else before
    if "negative_z" in before["flags"]:
        require(not after["negative_z"], "Backward normal after PNG staging")
        after["normal_repairs"] = repair
    if changes:
        with Image.open(src) as original, Image.open(dest) as new:
            # All authored channels must round-trip at the original resolution,
            # except the reserved blue channel.
            require(
                new.mode == image.mode and new.size == image.size and new.tobytes() == image.tobytes(),
                "PNG encoder changed pixels",
            )
            if "filter_far_to_1024" in changes:
                require(new.size == (1024, 1024), "Far size mismatch")
                return after, changes
            if rail or "reserve_swatch_tiles" in changes:
                return after, changes
            restored = new.resize(original.size, Image.Resampling.NEAREST)
            if "retain_strongest_paint_channel" in changes:
                expected = np.array(original)
                exclusive(expected)
                if expected.shape[2] == 3:
                    expected = np.pad(expected, ((0, 0), (0, 0), (0, 1)))
                require(np.array_equal(expected, np.asarray(restored)), "Mask channel drift")
                return after, changes
            if "negative_z" in before["flags"]:
                for top in range(0, original.height, 128):
                    box = (0, top, original.width, min(top + 128, original.height))
                    old = np.asarray(original.crop(box))
                    now = np.asarray(restored.crop(box))
                    valid = old[:, :, 2] >= 128
                    require(np.array_equal(old[valid], now[valid]), "Valid normals changed")
                    bad = old[~valid]
                    xy = bad[:, :2].astype(np.float64) / 127.5 - 1.0
                    retained = (bad[:, :3] != 0).any(1) & ((xy**2).sum(1) <= 1.012)
                    require(np.array_equal(bad[retained, :2], now[~valid][retained, :2]), "Normal XY drift")
                    require(np.array_equal(old[:, :, 3:], now[:, :, 3:]), "Normal alpha drift")
                return after, changes
            for band in original.getbands():
                if band == "B" and "clear_unused_blue" in changes:
                    continue
                require(
                    original.getchannel(band).tobytes() == restored.getchannel(band).tobytes(),
                    f"Channel drift {src.name} {band}",
                )
    return after, changes


def write_once(dest, data):
    if dest.exists():
        require(dest.read_bytes() == data, f"Conflicting output, use a fresh path: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as f:
        f.write(data)
    require(sha(dest.read_bytes()) == sha(data), dest)


def neutral_control(dest):
    """Explicitly disable all three color controls and all snow removal."""
    import io

    stream = io.BytesIO()
    Image.new("RGBA", (512, 512), (0, 0, 0, 0)).save(stream, format="PNG", compress_level=6)
    write_once(dest, stream.getvalue())
    with Image.open(dest) as restored:
        require(restored.getextrema() == ((0, 0),) * 4, "Non-neutral generated control")
