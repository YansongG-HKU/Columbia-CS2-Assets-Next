# St Paul’s Chapel: LOD1 portico UV correction

![Same-camera offline crop](portico-uv-comparison.jpg)

Reused the same four world corners and UV chart from the two corresponding LOD0 triangles. Only the six corner UV references of LOD1 faces 15056 and 15058 changed. Face 15056's zero UV double area is now 2.03518e-6. Both faces and 15,569 total LOD1 triangles reopened in Blender; positions, normals, rest of the mesh, and maps were not changed. Candidate SHA-256 `7cfbe9c4d63ff61e6a5f09b836e5705c226d654862bc27b7458ee23c0693c75d`.

A consolidated local snapshot has 7 FBX and 10 PNG files (not an import package). All seven FBX reopen with no zero-area triangles or identical same-winding triangle signatures at the tested rounding. Both window FBX retain the sixteen drum arches; all ten PNG files decode. Five LOD1 aliases point to existing main-level textures in the original manifest.

Still open: 1,307 LOD0 and 611 LOD1 legacy point-sampled triangles (26 sample locations, largely one shared swatch), which require grouped visual interpretation, not bulk replacement. The baseline far ControlMask is all-black RGB without alpha and was retained; the correct output contract is not established by offline analysis. No Editor, game, or release test. This is not full-model acceptance.
