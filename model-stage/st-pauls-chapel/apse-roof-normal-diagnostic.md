# St. Paul's Chapel — far apse roof diagnostic (2026-12-15)

Blender 4.3.2 offline only; the Next repository still refers to the same asset lineage. No original model or map was replaced. The original far FBX was independently loaded for a matched daylight preview with geometry, camera, base color, and lighting fixed.

![Original normal, isolated local diagnostic, and normal disabled](apse-roof-normal-diagnostic.jpg)

- Of 4,334 rasterized samples on 41 exterior roof triangles, 1,237 low-blue texels had unique ownership and were temporarily set to a neutral tangent normal. The other 4,193,067 texels and all other inputs stayed unchanged.
- The original map's black blotches disappear on the curved apse roof without altering the steel-blue base color. Among previously selected near-black probes on the target roof, those with mean RGB <10 fell from 287 to 0 in the NW view and 8 to 0 in the SE view; 139 non-target control probes were unchanged. These are selected local samples, not a whole-building acceptance.
- Reprojection from the middle model found no compatible source inside ±0.151 m. A broader probe admitted matches at median 0.634 m and maximum 0.998 m separation and was rejected as donor evidence. The preview instead uses only the neutral diagnostic.
- Far FBX SHA-256: `d2e1ef3ef1ef912128f843f7abba629319ff38a6f1a241cfe9df1d7d01880c87`. Local diagnostic map SHA-256: `194a318be164b634e8f8b8558b09624079516517d7b9fe172ff43d5ce3090a44`; map not uploaded.
- Next: bake a roof-only production map with atlas-border/mip checks; other wall artifacts, and the separate far ControlMask, remain open. Not an Editor test, model completion, or release.
