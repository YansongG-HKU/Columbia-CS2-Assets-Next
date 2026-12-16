# St. Paul's Chapel — exterior wall normal repair (offline)

[Same-camera Blender comparison](wall-strip-normal-comparison.jpg)

- Far FBX re-read unchanged: SHA-256 `d2e1ef3ef1ef912128f843f7abba629319ff38a6f1a241cfe9df1d7d01880c87`. Started from the previously corrected apse normal map (`82f6767aafebb9a9ce2e06e45cfcd7886bd282592b29eb6b3031bc0ee80166a0`).
- Five exterior wall triangles bound the repair. Changed only 512 low-blue texels exclusively owned by these faces, around visible probe locations. Used same-triangle donor normals on 276 texels and neutral fallback on 236. All other texels remain byte-identical after PNG read-back; no geometry, UV, or other material channel change.
- 137 target samples; negative Z counts at native/2×/4×/8×/16× box-reduced scales: 137/126/105/100/0 before, all zero after. The 352 other sampled points (including the repaired apse) read identically at every tested scale. These are offline samples, not game mip or renderer guarantees.
- Two fixed views confirm the lower entrance shadow band and sidewall strips are reduced. Unresolved dome points and distant ControlMask behavior were not patched. No Editor import, game acceptance, package, or release.

Candidate normal map SHA-256: `c21734da60cfa0e406aab538d37e34faaaaae64e61fc762886925ca9d0b815b6`. Map candidate remains on the cloud workspace.
