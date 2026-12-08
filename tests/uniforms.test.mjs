// Checks the uniform layouts in uniforms.js against the WGSL structs they describe, and
// the packer against the layouts. Run with `node --test tests/`.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { SIM_PARAMS, DAT_PARAMS, packUniforms } from "../uniforms.js";

const shaderDir = join(dirname(fileURLToPath(import.meta.url)), "..", "shaders");
const LAYOUTS = [SIM_PARAMS, DAT_PARAMS];

// WGSL uniform layout for the member types these structs use. Any other type fails the
// test, so a new kind of member has to be handled here and in uniforms.js together.
const WGSL_TYPES = {
  "u32": { type: "u32", size: 4, align: 4 },
  "f32": { type: "f32", size: 4, align: 4 },
  "vec4<u32>": { type: "vec4u", size: 16, align: 16 },
  "vec4<f32>": { type: "vec4f", size: 16, align: 16 },
};

/** Members of `struct name { ... }` in WGSL source, with offsets computed from the WGSL rules. */
function parseStruct(src, name) {
  const m = src.match(new RegExp(`struct\\s+${name}\\s*\\{([\\s\\S]*?)\\}`));
  if (!m) return null;
  const body = m[1].replace(/\/\/.*$/gm, "");
  let offset = 0, align = 4;
  const fields = [];
  for (const decl of body.split(",").map((d) => d.trim()).filter(Boolean)) {
    const dm = decl.match(/^(\w+)\s*:\s*(.+)$/);
    assert.ok(dm, `cannot parse member "${decl}" of ${name}`);
    const t = WGSL_TYPES[dm[2].replace(/\s+/g, "")];
    assert.ok(t, `${name}.${dm[1]}: type ${dm[2]} is not handled by uniforms.js`);
    offset = Math.ceil(offset / t.align) * t.align;
    fields.push({ name: dm[1], type: t.type, offset });
    offset += t.size;
    align = Math.max(align, t.align);
  }
  return { fields, size: Math.ceil(offset / align) * align };
}

const shaderFiles = readdirSync(shaderDir).filter((f) => f.endsWith(".wgsl"));

for (const layout of LAYOUTS) {
  test(`${layout.name} matches the struct in ${layout.shader}`, () => {
    const s = parseStruct(readFileSync(join(shaderDir, layout.shader), "utf8"), layout.name);
    assert.ok(s, `struct ${layout.name} not found in ${layout.shader}`);
    assert.deepEqual(layout.fields.map((f) => ({ ...f })), s.fields);
    assert.ok(s.size <= layout.size, `struct is ${s.size} bytes, buffer ${layout.size}`);
  });

  test(`every WGSL file declaring ${layout.name} agrees with it`, () => {
    for (const file of shaderFiles) {
      const s = parseStruct(readFileSync(join(shaderDir, file), "utf8"), layout.name);
      if (s) assert.deepEqual(layout.fields.map((f) => ({ ...f })), s.fields, file);
    }
  });

  test(`${layout.name}: every field lands at its offset`, () => {
    const values = {};
    let k = 1;
    for (const f of layout.fields) {
      values[f.name] = f.type.startsWith("vec4") ? [k++, k++, k++, k++] : k++;
      if (f.type.endsWith("f")) values[f.name] = Array.isArray(values[f.name]) ? values[f.name].map((x) => x + 0.25) : values[f.name] + 0.25;
    }
    const buf = packUniforms(layout, values);
    assert.equal(buf.byteLength, layout.size);
    const u32 = new Uint32Array(buf), f32 = new Float32Array(buf);
    const covered = new Set();
    for (const f of layout.fields) {
      const view = f.type === "u32" || f.type === "vec4u" ? u32 : f32;
      const want = [values[f.name]].flat();
      want.forEach((x, j) => { assert.equal(view[f.offset / 4 + j], x, `${f.name}[${j}]`); covered.add(f.offset / 4 + j); });
    }
    for (let i = 0; i < u32.length; i++) if (!covered.has(i)) assert.equal(u32[i], 0, `padding word ${i}`);
  });
}

test("packUniforms rejects missing, unknown and malformed fields", () => {
  const ok = Object.fromEntries(DAT_PARAMS.fields.map((f) => [f.name, f.type.startsWith("vec4") ? [0, 0, 0, 0] : 0]));
  assert.doesNotThrow(() => packUniforms(DAT_PARAMS, ok));
  const { gamma, ...missing } = ok;
  assert.throws(() => packUniforms(DAT_PARAMS, missing), /DatParams\.gamma is missing/);
  assert.throws(() => packUniforms(DAT_PARAMS, { ...ok, gama: 0.85 }), /no field "gama"/);
  assert.throws(() => packUniforms(DAT_PARAMS, { ...ok, box_pos: [0, 0, 0] }), /box_pos must have 4 components/);
  assert.throws(() => packUniforms(DAT_PARAMS, { ...ok, dt: [0, 0, 0, 0] }), /dt must be a number/);
});

test("undefined values are stored as a typed-array assignment stores them", () => {
  const vals = Object.fromEntries(DAT_PARAMS.fields.map((f) => [f.name, f.type.startsWith("vec4") ? [0, 0, 0, undefined] : undefined]));
  const buf = packUniforms(DAT_PARAMS, vals);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  assert.ok(Number.isNaN(f32[2]), "f32 field -> NaN");
  assert.equal(u32[0], 0, "u32 field -> 0");
  assert.ok(Number.isNaN(f32[11]), "vec4f component -> NaN");
});
