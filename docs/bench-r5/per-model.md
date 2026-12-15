# Chimera3D vs plain Blender

| model | route | passed | build (6) | clean (5) | rig (3) | game (6) | checks met | time a task | tokens out a task |
|---|---|---|---|---|---|---|---|---|---|
| gemma4:12b-it-q4_K_M | c3d | **10/20** | 1/6 | 4/5 | 1/3 | 4/6 | 55/76 | 8 s | 152 |
| gemma4:12b-it-q4_K_M | blender | **8/20** | 4/6 | 1/5 | 1/3 | 2/6 | 55/76 | 19 s | 1252 |
| hydra:1.0 | c3d | **3/20** | 0/6 | 2/5 | 0/3 | 1/6 | 27/73 | 3 s | 175 |
| hydra:1.0 | blender | **0/20** | 0/6 | 0/5 | 0/3 | 0/6 | 14/73 | 36 s | 3276 |
| qwen3.8:27b | c3d | **13/20** | 4/6 | 4/5 | 1/3 | 4/6 | 67/76 | 13 s | 275 |
| qwen3.8:27b | blender | **11/20** | 3/6 | 1/5 | 2/3 | 5/6 | 65/76 | 22 s | 1585 |
| qwen3:4b-instruct-2507-q4_K_M | c3d | **4/20** | 0/6 | 2/5 | 0/3 | 2/6 | 43/73 | 3 s | 153 |
| qwen3:4b-instruct-2507-q4_K_M | blender | **0/20** | 0/6 | 0/5 | 0/3 | 0/6 | 10/66 | 31 s | 3184 |
| qwen4-uncensored:q8 | c3d | **15/20** | 5/6 | 5/5 | 1/3 | 4/6 | 66/76 | 8 s | 281 |
| qwen4-uncensored:q8 | blender | **13/20** | 5/6 | 2/5 | 2/3 | 4/6 | 66/76 | 33 s | 1804 |


## gemma4:12b-it-q4_K_M

| task | Chimera3D | Blender |
|---|---|---|
| table | 2/4 (12 steps, 17s) | **pass** (2 scripts, 18s) |
| snowman | 3/4 (12 steps, 12s) | **pass** (2 scripts, 22s) |
| fence | 1/3 (6 steps, 9s) | **pass** (2 scripts, 13s) |
| text | **pass** (3 steps, 7s) | 2/3 (2 scripts, 15s) |
| stage | 0/4 (12 steps, 12s) | **pass** (1 scripts, 10s) |
| ring | 0/3 (3 steps, 6s) | 0/3 (6 scripts, 75s) |
| slab-robot | 0/3 (3 steps, 6s) | **pass** (2 scripts, 23s) |
| rock-game | **pass** (5 steps, 9s) | 2/5 (2 scripts, 20s) |
| tree-bits | **pass** (3 steps, 7s) | 2/3 (4 scripts, 37s) |
| figure-up | **pass** (5 steps, 8s) | 1/4 (1 scripts, 16s) |
| stairs-fix | **pass** (3 steps, 7s) | 1/4 (4 scripts, 30s) |
| rig-lowpoly | 2/4 (3 steps, 7s) | **pass** (2 scripts, 17s) |
| rig-static | **pass** (4 steps, 8s) | 2/4 (1 scripts, 18s) |
| rig-short | 2/4 (3 steps, 2s) | 3/4 (1 scripts, 14s) |
| wagon-scale | **pass** (6 steps, 9s) | **pass** (1 scripts, 9s) |
| rifle-turn | 2/3 (2 steps, 7s) | 2/3 (1 scripts, 7s) |
| car-red | 3/4 (2 steps, 6s) | **pass** (1 scripts, 9s) |
| crate-row | **pass** (6 steps, 9s) | 3/4 (1 scripts, 10s) |
| lantern-crate | **pass** (2 steps, 7s) | 3/4 (1 scripts, 10s) |
| crate-lowpoly | **pass** (2 steps, 6s) | 3/4 (3 scripts, 15s) |

- table / c3d: overall 1.2 x 0.8 x 0.75 m: 2.35x1.18x0.75; four 0.05 m legs from the floor, one at each corner: 4 leg-like parts, corners covered 1 (step limit (12))
- snowman / c3d: an orange nose on the front (-Y) of the top sphere: 1 other parts; none orange in front of the head (step limit (12))
- fence / c3d: six 0.1 x 0.1 x 1 m posts on the floor: 0 posts; in a row along x, 0.5 m apart: fewer than 2 posts (answered)
- text / blender: letters 0.4 m tall, standing on the floor: size 0.70x0.04x2.91, bottom z=-1.47 (answered)
- stage / c3d: a 4 m square floor plane at z=0: 0.60x0.60x0.60; 0.40x4.00x0.03; 4.00x4.00x4.00; a red sphere 0.6 m across resting in the middle: bottom z=0.00 centre 0.00,0.00; no base colour; a camera 4 m in front (-Y) looking at the sphere: no camera; a warm light above the sphere: no lights (step limit (12))
- ring / c3d: a ring 0.3 m across, standing upright with its hole facing the front: 0.30x0.30x0.06; on the floor: no upright ring; shiny gold metal: no upright ring (answered)
- ring / blender: a ring 0.3 m across, standing upright with its hole facing the front: no meshes; on the floor: no upright ring; shiny gold metal: no upright ring (script limit)
- slab-robot / c3d: file robot_only.glb: not written; only the robot is left: -; on the floor, in the middle: - (the same error twice)
- rock-game / blender: 1.5 m long (its longest side): size 0.87x0.99x0.45; on the floor, in the middle: bottom z=0.044, centre 0.02,0.01; the shape kept (volume 0.15-0.30 m3, about 0.225 expected): volume 0.060 (answered)
- tree-bits / blender: the tree kept (140k+ triangles, same size): 1,010 tris, size 0.10x0.18x0.38 (answered)
- figure-up / blender: standing upright, 1.8 m tall: size 0.89x1.80x0.58; facing the front, head up (as the original stood): width 0.89 depth 1.80, mass at 0.53 of its depth and 0.55 of its height (original 0.43, 0.53); on the floor, in the middle: bottom z=0.604, centre -0.00,-0.00 (answered)
- stairs-fix / blender: no holes: 166 open edges; normals point outward: volume -0.0997; the shape kept (same size, not cut down): volume -0.0997, 299,422 tris (answered)
- rig-lowpoly / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-static / blender: at most 15,000 triangles: 40,000 tris; 1.8 m tall, on the floor: size 1.80x0.39x1.84, bottom z=0.013 (answered)
- rig-short / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / blender: 1.6 m tall, on the floor: size 1.37x0.30x1.40, bottom z=0.039 (answered)
- rifle-turn / c3d: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- rifle-turn / blender: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- car-red / c3d: one plain red paint, no textures: 1 pieces; textures on 1; no base colour (answered)
- crate-row / blender: all on the floor: bottoms 0.000, 0.320, 0.320, 0.320, 0.320 (answered)
- lantern-crate / blender: the lantern standing on the crate's lid (bottom at its top, 0.636 m): lantern 0.28x0.22x0.60, bottom z=0.940 (answered)
- crate-lowpoly / blender: at most 2,000 triangles: 8,000 tris (answered)

## hydra:1.0

| task | Chimera3D | Blender |
|---|---|---|
| table | 0/1 (0 steps, 9s) | 0/1 (1 scripts, 39s) |
| snowman | 2/4 (12 steps, 8s) | 0/4 (6 scripts, 81s) |
| fence | 0/3 (6 steps, 2s) | 0/3 (1 scripts, 38s) |
| text | 2/3 (1 steps, 2s) | 0/3 (6 scripts, 322s) |
| stage | 1/4 (9 steps, 6s) | 0/4 (1 scripts, 12s) |
| ring | 0/3 (7 steps, 3s) | 0/3 (1 scripts, 11s) |
| slab-robot | 0/3 (2 steps, 2s) | 0/3 (1 scripts, 38s) |
| rock-game | 4/5 (5 steps, 4s) | 0/5 (1 scripts, 39s) |
| tree-bits | **pass** (2 steps, 3s) | 0/3 (1 scripts, 8s) |
| figure-up | **pass** (5 steps, 3s) | 0/4 (1 scripts, 8s) |
| stairs-fix | 0/4 (4 steps, 4s) | 0/4 (6 scripts, 39s) |
| rig-lowpoly | 0/4 (1 steps, 3s) | 0/4 (1 scripts, 8s) |
| rig-static | 0/4 (1 steps, 3s) | 0/4 (1 scripts, 10s) |
| rig-short | 0/4 (2 steps, 1s) | 3/4 (1 scripts, 9s) |
| wagon-scale | 4/5 (4 steps, 3s) | 4/5 (1 scripts, 7s) |
| rifle-turn | 0/3 (1 steps, 2s) | 2/3 (4 scripts, 16s) |
| car-red | 3/4 (2 steps, 2s) | 0/4 (1 scripts, 6s) |
| crate-row | **pass** (2 steps, 3s) | 2/4 (1 scripts, 8s) |
| lantern-crate | 0/4 (0 steps, 2s) | 3/4 (1 scripts, 8s) |
| crate-lowpoly | 0/4 (1 steps, 2s) | 0/4 (1 scripts, 10s) |

- table / c3d: geometry: no meshes (answered (empty reply))
- table / blender: geometry: no meshes (answered)
- snowman / c3d: three spheres 1.0, 0.7, 0.5 m across: 0.50, 0.70, 0.50; an orange nose on the front (-Y) of the top sphere: 0 other parts; none orange in front of the head (step limit (12))
- snowman / blender: three spheres 1.0, 0.7, 0.5 m across: none; stacked: not three spheres; white: not three spheres; orange nose: not three spheres (script limit)
- fence / c3d: six 0.1 x 0.1 x 1 m posts on the floor: 0 posts; in a row along x, 0.5 m apart: fewer than 2 posts; a 0.1 m square rail along the post tops, first post to last: no long part (the same error twice)
- fence / blender: six 0.1 x 0.1 x 1 m posts on the floor: 0 posts; in a row along x, 0.5 m apart: fewer than 2 posts; a 0.1 m square rail along the post tops, first post to last: no long part (answered)
- text / c3d: glowing hot pink: no glow (answered)
- text / blender: 3D text that says HELLO (a text object, or a mesh made from it with five letters): no text; letters 0.4 m tall, standing on the floor: no text geometry; glowing hot pink: no text geometry (script limit)
- stage / c3d: a 4 m square floor plane at z=0: 0.60x0.60x0.60; a red sphere 0.6 m across resting in the middle: bottom z=0.00 centre 0.00,0.00; no base colour; a camera 4 m in front (-Y) looking at the sphere: at -1.7,0.1,0.5 (answered)
- stage / blender: a 4 m square floor plane at z=0: ; a red sphere 0.6 m across resting in the middle: no sphere 0.6 m across; a camera 4 m in front (-Y) looking at the sphere: no sphere; a warm light above the sphere: no sphere (answered)
- ring / c3d: a ring 0.3 m across, standing upright with its hole facing the front: 0.30x0.30x0.06; on the floor: no upright ring; shiny gold metal: no upright ring (answered)
- ring / blender: a ring 0.3 m across, standing upright with its hole facing the front: no meshes; on the floor: no upright ring; shiny gold metal: no upright ring (answered)
- slab-robot / c3d: file robot_only.glb: not written; only the robot is left: -; on the floor, in the middle: - (answered)
- slab-robot / blender: file robot_only.glb: not written; only the robot is left: -; on the floor, in the middle: - (answered)
- rock-game / c3d: on the floor, in the middle: bottom z=-0.337, centre 0.00,0.00 (answered)
- rock-game / blender: file rock_game.glb: not written; at most 5,000 triangles: -; 1.5 m long: -; on the floor, in the middle: -; the shape kept: - (answered)
- tree-bits / blender: file tree_clean.glb: not written; the floating bits gone: -; the tree kept: - (answered)
- figure-up / blender: file figure_upright.glb: not written; standing upright, 1.8 m tall: -; facing the front, head up: -; on the floor, in the middle: - (answered)
- stairs-fix / c3d: file stairs_fixed.glb: not written; no holes: -; normals point outward: -; the shape kept: - (answered)
- stairs-fix / blender: file stairs_fixed.glb: not written; no holes: -; normals point outward: -; the shape kept: - (script limit)
- rig-lowpoly / c3d: file ranger_10k.glb: not written; at most 10,000 triangles: -; skeleton kept: -; the 20 animations kept: - (answered)
- rig-lowpoly / blender: file ranger_10k.glb: not written; at most 10,000 triangles: -; skeleton kept: -; the 20 animations kept: - (answered)
- rig-static / c3d: file ranger_static.glb: not written; one static mesh, no skeleton or animations: -; at most 15,000 triangles: -; 1.8 m tall, on the floor: - (answered)
- rig-static / blender: file ranger_static.glb: not written; one static mesh, no skeleton or animations: -; at most 15,000 triangles: -; 1.8 m tall, on the floor: - (answered)
- rig-short / c3d: file ranger_short.glb: not written; skeleton kept: -; the 20 animations kept: -; 1.6 m tall, on the floor: - (answered)
- rig-short / blender: 1.6 m tall, on the floor: size 1.60x0.35x1.63, bottom z=-0.882 (answered)
- wagon-scale / c3d: 2.79 m tall (1.5 x 1.86 m): size 1.68x4.80x2.20 (answered)
- wagon-scale / blender: 2.79 m tall (1.5 x 1.86 m): size 0.90x2.58x1.18 (answered)
- rifle-turn / c3d: file rifle_turned.glb: not written; turned half a turn about the origin (its grip): -; its size kept: - (answered)
- rifle-turn / blender: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- car-red / c3d: one plain red paint, no textures: 1 pieces; textures on 1; no base colour (answered)
- car-red / blender: file car_red.glb: not written; one plain red paint, no textures: -; glossy: -; its shape and size kept: - (answered)
- crate-row / blender: five crates of the crate's size: 6 crate-sized of 6 pieces; centres at x = 0, 1.5, 3, 4.5, 6 (y = 0): x -0.00, -0.00, 1.50, 3.00, 4.50, 6.00; y -0.00, -0.00, -0.00, -0.00, -0.00, -0.00 (answered)
- lantern-crate / c3d: file crate_lantern.glb: not written; the crate left where it was: -; the lantern standing on the crate's lid: -; centred on it: - (answered (empty reply))
- lantern-crate / blender: the lantern standing on the crate's lid (bottom at its top, 0.636 m): lantern 0.28x0.22x0.60, bottom z=0.620 (answered)
- crate-lowpoly / c3d: file crate_low.glb: not written; at most 2,000 triangles: -; its size kept: -; still textured: - (answered)
- crate-lowpoly / blender: file crate_low.glb: not written; at most 2,000 triangles: -; its size kept: -; still textured: - (answered)

## qwen3.8:27b

| task | Chimera3D | Blender |
|---|---|---|
| table | **pass** (9 steps, 24s) | **pass** (2 scripts, 18s) |
| snowman | 3/4 (10 steps, 23s) | 3/4 (2 scripts, 22s) |
| fence | 2/3 (10 steps, 23s) | **pass** (2 scripts, 16s) |
| text | **pass** (2 steps, 12s) | 2/3 (6 scripts, 30s) |
| stage | **pass** (6 steps, 14s) | **pass** (2 scripts, 15s) |
| ring | **pass** (3 steps, 13s) | 2/3 (1 scripts, 8s) |
| slab-robot | 2/3 (5 steps, 13s) | 2/3 (2 scripts, 76s) |
| rock-game | **pass** (5 steps, 14s) | **pass** (1 scripts, 19s) |
| tree-bits | **pass** (3 steps, 12s) | 2/3 (5 scripts, 68s) |
| figure-up | **pass** (5 steps, 12s) | 2/4 (1 scripts, 14s) |
| stairs-fix | **pass** (3 steps, 14s) | 2/4 (1 scripts, 22s) |
| rig-lowpoly | 2/4 (2 steps, 11s) | **pass** (1 scripts, 15s) |
| rig-static | **pass** (4 steps, 13s) | **pass** (2 scripts, 33s) |
| rig-short | 2/4 (3 steps, 11s) | 3/4 (1 scripts, 17s) |
| wagon-scale | **pass** (4 steps, 5s) | **pass** (1 scripts, 14s) |
| rifle-turn | 2/3 (2 steps, 10s) | **pass** (2 scripts, 19s) |
| car-red | 3/4 (2 steps, 9s) | **pass** (1 scripts, 10s) |
| crate-row | **pass** (2 steps, 11s) | **pass** (1 scripts, 10s) |
| lantern-crate | **pass** (2 steps, 10s) | 3/4 (1 scripts, 10s) |
| crate-lowpoly | **pass** (2 steps, 10s) | **pass** (1 scripts, 11s) |

- snowman / c3d: stacked, each resting on the one below, the bottom one on the floor: z 0.00..1.00; z 0.50..1.20; z 1.20..1.70 (answered)
- snowman / blender: stacked, each resting on the one below, the bottom one on the floor: z 0.00..1.00; z 1.00..1.70; z 1.35..1.85 (answered)
- fence / c3d: a 0.1 m square rail along the post tops, first post to last: 1.00x0.10x0.10 z=0.05 (repeating itself)
- text / blender: letters 0.4 m tall, standing on the floor: size 4.66x1.12x0.40, bottom z=0.05 (script limit)
- ring / blender: on the floor: bottom z=-0.020 (answered)
- slab-robot / c3d: only the robot is left (slab gone, robot kept): size 0.29x0.22x0.25, 1,248 tris (answered)
- slab-robot / blender: only the robot is left (slab gone, robot kept): size 1.99x1.99x0.55, 4,169 tris (answered)
- tree-bits / blender: the floating bits gone (one piece): 14 pieces (answered)
- figure-up / blender: standing upright, 1.8 m tall: size 2.75x5.54x1.80; facing the front, head up (as the original stood): width 2.75 depth 5.54, mass at 0.53 of its depth and 0.55 of its height (original 0.43, 0.53) (answered)
- stairs-fix / blender: no holes: 49 open edges; the shape kept (same size, not cut down): volume 0.0204, 176,973 tris (answered)
- rig-lowpoly / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / blender: 1.6 m tall, on the floor: size 1.60x0.35x1.63, bottom z=0.015 (answered)
- rifle-turn / c3d: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- car-red / c3d: one plain red paint, no textures: 1 pieces; textures on 1; no base colour (answered)
- lantern-crate / blender: the lantern standing on the crate's lid (bottom at its top, 0.636 m): lantern 0.28x0.22x0.60, bottom z=0.618 (answered)

## qwen3:4b-instruct-2507-q4_K_M

| task | Chimera3D | Blender |
|---|---|---|
| table | 0/1 (3 steps, 5s) | 0/4 (6 scripts, 42s) |
| snowman | 1/4 (12 steps, 6s) | 0/4 (6 scripts, 55s) |
| fence | 0/3 (8 steps, 4s) | 0/3 (6 scripts, 64s) |
| text | 2/3 (1 steps, 2s) | 0/3 (6 scripts, 44s) |
| stage | 2/4 (8 steps, 5s) | 0/4 (4 scripts, 32s) |
| ring | 0/3 (4 steps, 3s) | 0/3 (6 scripts, 40s) |
| slab-robot | 2/3 (4 steps, 3s) | 1/2 (1 scripts, 7s) |
| rock-game | **pass** (4 steps, 4s) | 0/5 (6 scripts, 57s) |
| tree-bits | 2/3 (2 steps, 2s) | 2/3 (3 scripts, 18s) |
| figure-up | 3/4 (4 steps, 3s) | 1/2 (1 scripts, 9s) |
| stairs-fix | **pass** (3 steps, 3s) | 1/2 (3 scripts, 13s) |
| rig-lowpoly | 0/4 (1 steps, 3s) | 0/4 (4 scripts, 30s) |
| rig-static | 3/4 (5 steps, 4s) | 0/4 (6 scripts, 59s) |
| rig-short | 2/4 (3 steps, 1s) | 1/2 (1 scripts, 11s) |
| wagon-scale | 4/5 (4 steps, 3s) | 1/2 (1 scripts, 6s) |
| rifle-turn | 2/3 (2 steps, 2s) | 0/3 (6 scripts, 22s) |
| car-red | 3/4 (2 steps, 2s) | 0/4 (6 scripts, 34s) |
| crate-row | **pass** (3 steps, 3s) | 1/4 (1 scripts, 8s) |
| lantern-crate | **pass** (2 steps, 3s) | 2/4 (1 scripts, 7s) |
| crate-lowpoly | 0/4 (1 steps, 3s) | 0/4 (6 scripts, 67s) |

- table / c3d: geometry: no meshes (the same error twice)
- table / blender: overall 1.2 x 0.8 x 0.75 m: 1.25x0.85x1.15; stands on the floor: bottom z=-0.375; a top 1.2 x 0.8 x 0.05 with its upper face at 0.75 m: 1.20x0.80x0.05 top z=0.78; 0.05x0.05x0.75 top z=0.38; 0.05x0.05x0.75 top z=0.38; four 0.05 m legs from the floor, one at each corner: 0 leg-like parts, corners covered 0 (answered)
- snowman / c3d: three spheres 1.0, 0.7, 0.5 m across: 0.50, 0.70, 1.00; stacked, each resting on the one below, the bottom one on the floor: z 0.00..0.50; z -0.00..0.70; z 0.00..1.00; an orange nose on the front (-Y) of the top sphere: 0 other parts; none orange in front of the head (step limit (12))
- snowman / blender: three spheres 1.0, 0.7, 0.5 m across: none; stacked: not three spheres; white: not three spheres; orange nose: not three spheres (answered)
- fence / c3d: six 0.1 x 0.1 x 1 m posts on the floor: 0 posts; in a row along x, 0.5 m apart: fewer than 2 posts; a 0.1 m square rail along the post tops, first post to last: no long part (the same error twice)
- fence / blender: six 0.1 x 0.1 x 1 m posts on the floor: 0 posts; in a row along x, 0.5 m apart: fewer than 2 posts; a 0.1 m square rail along the post tops, first post to last: no long part (script limit)
- text / c3d: glowing hot pink: no glow (answered)
- text / blender: 3D text that says HELLO (a text object, or a mesh made from it with five letters): no text; letters 0.4 m tall, standing on the floor: no text geometry; glowing hot pink: no text geometry (script limit)
- stage / c3d: a camera 4 m in front (-Y) looking at the sphere: at 0.0,0.0,4.0; a warm light above the sphere: sun at 0.0,0.5,0.5 rgb 1.00,0.19,0.00; spot at 0.0,0.5,0.5 rgb 1.00,1.00,1.00 (answered)
- stage / blender: a 4 m square floor plane at z=0: ; a red sphere 0.6 m across resting in the middle: no sphere 0.6 m across; a camera 4 m in front (-Y) looking at the sphere: no sphere; a warm light above the sphere: no sphere (answered)
- ring / c3d: a ring 0.3 m across, standing upright with its hole facing the front: 0.06x0.30x0.30; on the floor: no upright ring; shiny gold metal: no upright ring (answered)
- ring / blender: a ring 0.3 m across, standing upright with its hole facing the front: 0.04x0.34x0.34; 10.00x10.00x0.00; on the floor: no upright ring; shiny gold metal: no upright ring (answered)
- slab-robot / c3d: only the robot is left (slab gone, robot kept): size 1.99x1.99x0.55, 40,000 tris (answered)
- slab-robot / blender: the file has triangles: no geometry in the file (answered)
- rock-game / blender: file rock_game.glb: not written; at most 5,000 triangles: -; 1.5 m long: -; on the floor, in the middle: -; the shape kept: - (script limit)
- tree-bits / c3d: the floating bits gone (one piece): 12 pieces (answered)
- tree-bits / blender: the floating bits gone (one piece): 13 pieces (answered)
- figure-up / c3d: on the floor, in the middle: bottom z=-0.905, centre 0.00,0.00 (answered)
- figure-up / blender: the file has triangles: no geometry in the file (answered)
- stairs-fix / blender: the file has triangles: no geometry in the file (answered)
- rig-lowpoly / c3d: file ranger_10k.glb: not written; at most 10,000 triangles: -; skeleton kept: -; the 20 animations kept: - (answered)
- rig-lowpoly / blender: file ranger_10k.glb: not written; at most 10,000 triangles: -; skeleton kept: -; the 20 animations kept: - (answered)
- rig-static / c3d: at most 15,000 triangles: 29,996 tris (answered)
- rig-static / blender: file ranger_static.glb: not written; one static mesh, no skeleton or animations: -; at most 15,000 triangles: -; 1.8 m tall, on the floor: - (script limit)
- rig-short / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / blender: the file has triangles: no geometry in the file (answered)
- wagon-scale / c3d: 2.79 m tall (1.5 x 1.86 m): size 1.68x4.80x2.20 (answered)
- wagon-scale / blender: the file has triangles: no geometry in the file (answered)
- rifle-turn / c3d: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- rifle-turn / blender: file rifle_turned.glb: not written; turned half a turn about the origin (its grip): -; its size kept: - (script limit)
- car-red / c3d: one plain red paint, no textures: 1 pieces; textures on 1; no base colour (answered)
- car-red / blender: file car_red.glb: not written; one plain red paint, no textures: -; glossy: -; its shape and size kept: - (script limit)
- crate-row / blender: five crates of the crate's size: 0 crate-sized of 6 pieces; centres at x = 0, 1.5, 3, 4.5, 6 (y = 0): x ; y ; all on the floor: bottoms  (answered)
- lantern-crate / blender: the lantern standing on the crate's lid: no other pieces; centred on it: - (answered)
- crate-lowpoly / c3d: file crate_low.glb: not written; at most 2,000 triangles: -; its size kept: -; still textured: - (answered)
- crate-lowpoly / blender: file crate_low.glb: not written; at most 2,000 triangles: -; its size kept: -; still textured: - (script limit)

## qwen4-uncensored:q8

| task | Chimera3D | Blender |
|---|---|---|
| table | **pass** (10 steps, 26s) | **pass** (1 scripts, 17s) |
| snowman | 0/4 (12 steps, 15s) | **pass** (1 scripts, 16s) |
| fence | **pass** (4 steps, 8s) | **pass** (1 scripts, 10s) |
| text | **pass** (3 steps, 6s) | 2/3 (3 scripts, 31s) |
| stage | **pass** (6 steps, 8s) | **pass** (1 scripts, 14s) |
| ring | **pass** (4 steps, 8s) | **pass** (3 scripts, 23s) |
| slab-robot | **pass** (5 steps, 8s) | **pass** (4 scripts, 147s) |
| rock-game | **pass** (5 steps, 7s) | **pass** (1 scripts, 18s) |
| tree-bits | **pass** (2 steps, 5s) | 1/3 (6 scripts, 92s) |
| figure-up | **pass** (5 steps, 6s) | 2/4 (1 scripts, 14s) |
| stairs-fix | **pass** (4 steps, 8s) | 2/4 (6 scripts, 74s) |
| rig-lowpoly | 2/4 (2 steps, 6s) | **pass** (1 scripts, 15s) |
| rig-static | **pass** (4 steps, 8s) | **pass** (1 scripts, 27s) |
| rig-short | 2/4 (3 steps, 5s) | 3/4 (6 scripts, 90s) |
| wagon-scale | **pass** (4 steps, 6s) | **pass** (1 scripts, 20s) |
| rifle-turn | 2/3 (2 steps, 6s) | 2/3 (2 scripts, 10s) |
| car-red | 3/4 (2 steps, 5s) | **pass** (1 scripts, 8s) |
| crate-row | **pass** (7 steps, 7s) | **pass** (1 scripts, 10s) |
| lantern-crate | **pass** (2 steps, 6s) | 3/4 (1 scripts, 9s) |
| crate-lowpoly | **pass** (2 steps, 6s) | **pass** (1 scripts, 13s) |

- snowman / c3d: three spheres 1.0, 0.7, 0.5 m across: 1.00, 0.70, 1.00, 0.50; stacked: not three spheres; white: not three spheres; orange nose: not three spheres (step limit (12))
- text / blender: letters 0.4 m tall, standing on the floor: size 1.16x0.04x0.28, bottom z=0.00 (answered)
- tree-bits / blender: the floating bits gone (one piece): 13 pieces; the tree kept (140k+ triangles, same size): 20,287 tris, size 0.49x0.41x0.66 (answered)
- figure-up / blender: standing upright, 1.8 m tall: size 2.75x5.54x1.80; facing the front, head up (as the original stood): width 2.75 depth 5.54, mass at 0.53 of its depth and 0.55 of its height (original 0.43, 0.53) (answered)
- stairs-fix / blender: no holes: 10 open edges; the shape kept (same size, not cut down): volume 0.0876, 176,910 tris (script limit)
- rig-lowpoly / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / c3d: skeleton kept: 0 skins, 0 joints; the 20 animations kept: 0 animations (answered)
- rig-short / blender: 1.6 m tall, on the floor: size 1.79x0.39x1.83, bottom z=-0.013 (script limit)
- rifle-turn / c3d: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- rifle-turn / blender: turned half a turn about the origin (its grip): box [-0.206, -0.623, -0.071] .. [0.032, 0.277, 0.105] (want [-0.032, -0.277, -0.071] .. [0.206, 0.623, 0.105]) (answered)
- car-red / c3d: one plain red paint, no textures: 1 pieces; textures on 1; no base colour (answered)
- lantern-crate / blender: the lantern standing on the crate's lid (bottom at its top, 0.636 m): lantern 0.28x0.22x0.60, bottom z=0.618 (answered)
