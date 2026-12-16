# St. Paul's Chapel · green dome normal-map speckles

A local repair improves the black speckles on the far dome. The selected candidate changes 1,165 texels with exclusive dome-chart ownership, mostly using stable nearby normal directions. A second guard excludes any changed texel sampled by non-dome controls at up to 8× box filtering. Only the far normal map changes; the green tile color, earlier apse and wall corrections, base geometry, UVs and the lantern are preserved.

| Simulated filtering | Negative local Z, before → after (42,000 dome samples) | Non-dome control changes |
|---|---:|---:|
| 1× | 3,119 → 461 | 0 |
| 2× | 2,591 → 371 | 0 |
| 4× | 1,676 → 435 | 0 |
| 8× | 1,194 → 305 | 0 |
| 16× | 174 → 0 | 590; max channel delta 12.54/255 |

The 16× result is very coarse atlas mixing, not a guarantee of no change at game distance. [Matched Blender views](st-pauls-dome-normal-speckles.jpg). The far ControlMask is still the original RGB asset: do not infer an alpha or incorporate the sparse projection diagnostic. This is a targeted offline model repair, not full editor/game validation. No mesh, texture binary, package or release is attached.
