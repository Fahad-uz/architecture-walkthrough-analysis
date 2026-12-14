import assert from "node:assert/strict";
import test from "node:test";
import { BoxGeometry, Mesh, Vector3 } from "three";
import { MeshBVH, StaticGeometryGenerator } from "three-mesh-bvh";
import { createCapsuleResolver } from "../src/capsuleCollision.ts";
import { CAPSULE_RADIUS, EYE_HEIGHT, isStructuralColliderName } from "../src/navigation.ts";

function doorway(width: number, jambs: boolean) {
  const meshes: Mesh[] = [];
  for (const sign of [-1, 1]) {
    for (const [name, length, offset] of [
      ["Wall_001", 2, 1], ["DoorJamb_001_0.00", 0.06, -0.03],
    ] as const) {
      if (!isStructuralColliderName(name) || (!jambs && name.startsWith("Door"))) continue;
      const mesh = new Mesh(new BoxGeometry(length, 2.1, 0.12));
      mesh.position.set(sign * (width / 2 + offset), 1.05, 0);
      mesh.updateMatrixWorld(true);
      meshes.push(mesh);
    }
  }
  return new MeshBVH(new StaticGeometryGenerator(meshes).generate());
}

for (const [width, jambs, passable] of [
  [0.57, false, false], [0.617, true, false], [0.70, true, false], [0.90, true, true],
] as const) {
  test(`player crossing a ${width} m opening with jambs=${jambs}`, () => {
    const resolve = createCapsuleResolver();
    const bvh = doorway(width, jambs);
    for (const step of [0.025, 0.07, 0.14]) {
      const player = new Vector3(0, EYE_HEIGHT, 0.8);
      for (let i = 0; i < 80; i++) {
        const previous = player.clone();
        player.z -= step;
        resolve(bvh, previous, player);
        if (!passable) assert.ok(player.z > 0, "squeezed between the jambs");
      }
      if (passable) assert.ok(player.z < -0.6);
    }
  });
}

test("an oblique approach slides along the wall and permits backing away", () => {
  const resolve = createCapsuleResolver();
  const bvh = doorway(0.9, true);
  const player = new Vector3(1.8, EYE_HEIGHT, 0.4);
  for (let i = 0; i < 10; i++) {
    const previous = player.clone();
    player.add(new Vector3(-0.05, 0, -0.07));
    resolve(bvh, previous, player);
  }
  assert.ok(Math.abs(player.z - 0.06 - CAPSULE_RADIUS) < 0.001);
  assert.ok(Math.abs(player.x - 1.3) < 0.001);
  const previous = player.clone();
  player.z += 0.12;
  resolve(bvh, previous, player);
  assert.ok(player.z > 0.47);
});
