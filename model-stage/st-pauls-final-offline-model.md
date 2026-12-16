# St. Paul's Chapel — offline model verification

[Near and distant model renders](st-pauls-final-offline-model.jpg)

- Consolidated the previously repaired portico UVs, dome tiles, apse, walls, and distant normal map into one model candidate. The legacy archived asset is not a second model candidate.
- Matched three distant gable roofs to the native middle mesh's reddish tile color: 12 triangles' exclusive atlas pixels, with no changes to non-target UV samples. Corrected the dome's visible ring shading on 96 slope triangles; their 24 shared ring vertices' corner normal discontinuity is now 0°, down from a maximum 74.09°. Geometry and UV coordinates did not change during the ring repair.
- Corrected near and middle FBX texture references to point to their sibling PNG files. Blender 4.3.2 reopened seven FBX files from a standalone directory and resolved their declared local PNG dependencies. Ten maps decoded and five shared LOD1 texture aliases resolve. Body meshes have 22,653 / 15,569 / 1,396 triangles; the worst of sixteen whole-body silhouette comparisons remained 96.26%.
- The original far ControlMask was retained. This offline result does not infer how the game interprets its alpha, and does not test in-game lighting, glass, Editor import or release packaging. No model binaries included in this evidence update.
