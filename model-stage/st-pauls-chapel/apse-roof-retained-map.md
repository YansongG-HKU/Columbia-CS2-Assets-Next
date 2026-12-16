# St. Paul's Chapel: retain local roof normal detail at LOD2

![Fixed daylight comparison, original atlas and scoped normal candidate](apse-roof-retained-map.jpg)

Follow-up to the isolated flat-normal diagnostic. The new offline map replaces the same 1,237 unambiguously owned, backward-facing texels on the apse roof. It uses nearby valid normals for 962 texels (minimum three donors, same source triangle, within four texels, bounded to a 23.3° tilt) and a neutral normal for the remaining 275. It does not use misaligned LOD1 geometry as a donor. The remaining 4,193,067 texels and every other map remained identical; far FBX/UV unchanged.

- At the same 350 selected roof probes, backward-facing samples (blue <128 after bilinear filtering) were 341/304/206/84/29 before and zero in all five bins after, testing original, 2×, 4×, 8× and 16× box-filtered approximations. The 139 non-roof reference probes had unchanged values. This rules out sampled atlas bleed in this test, not all possible GPU filters or game behavior.
- In the paired original-resolution Blender renders (same FBX, daylight and camera), near-black samples fell from 287 to 0 in the NW view and 8 to 0 in the SE view; non-roof control pixels unchanged. Does not cover separate wall artifacts.
- Candidate map SHA-256 `82f6767aafebb9a9ce2e06e45cfcd7886bd282592b29eb6b3031bc0ee80166a0` only on cloud; evidence only in this draft. No material or asset replacement, Editor, shipping, packaging or game validation. Far ControlMask still separate.
