extends Node3D
class_name TinyNedoCloth
## Drop-in Godot 4.3+ RenderingDevice compute node for Tiny-NeDO v2 neural cloth.
## Drives the 22.5 KB FP16 V-cycle optimizer (`weights/tiny_nedo_v2_w32.f16.bin`)
## directly on Vulkan / Metal / D3D12 via RenderingDevice.

@export_file("*.bin") var weights_f16_path: String = "res://weights/tiny_nedo_v2_w32.f16.bin"
@export var target_mesh_instance: MeshInstance3D
@export var substeps: int = 2
@export var iterations: int = 8
@export var gravity: float = 9.81
@export var damping: float = 0.35
@export var stretch_mu: float = 30.0
@export var area_ka: float = 30.0
@export var warp_scale: float = 1.0
@export var weft_scale: float = 1.0
@export var wind_velocity: Vector3 = Vector3(1.5, 0.0, -3.5)
@export var wind_drag: float = 0.24
@export var wind_lift: float = 0.12
@export var floor_y: float = 0.0
@export var capsule_colliders: Array[CollisionShape3D] = []
@export var pin_bone_attachment: BoneAttachment3D

var _rd: RenderingDevice
var _shader_rid: RID
var _pipeline_rids: Dictionary = {}
var _buffers: Dictionary = {}
var _num_verts: int = 0
var _num_faces: int = 0
var _num_clusters: int = 0
var _reduce_parts: int = 0
var _pin_offsets: Array = [] # [{idx, local_offset}]
var _pinned_flags: PackedFloat32Array

func _ready() -> void:
	if target_mesh_instance == null or target_mesh_instance.mesh == null:
		return
	_rd = RenderingServer.create_local_rendering_device()
	if _rd == null:
		push_error("TinyNedoCloth requires Forward+ or Mobile renderer (RenderingDevice).")
		return
	_init_from_mesh(target_mesh_instance.mesh)

func _init_from_mesh(mesh: Mesh) -> void:
	var arrays := mesh.surface_get_arrays(0)
	var verts: PackedVector3Array = arrays[Mesh.ARRAY_VERTEX]
	var indices: PackedInt32Array = arrays[Mesh.ARRAY_INDEX]
	var colors: PackedColorArray = arrays[Mesh.ARRAY_COLOR] if arrays[Mesh.ARRAY_COLOR] != null else PackedColorArray()

	_num_verts = verts.size()
	_num_faces = indices.size() / 3
	_reduce_parts = int(ceil(float(_num_verts) / 64.0))

	# 1. Load 22.5 KB packed FP16 weights (`tiny_nedo_v2_w32.f16.bin`)
	var w_bytes := FileAccess.get_file_as_bytes(weights_f16_path)
	assert(w_bytes.size() == 22544, "Expected 22,544 bytes for tiny_nedo_v2_w32.f16.bin")
	_buffers["weights"] = _rd.storage_buffer_create(w_bytes.size(), w_bytes)

	# 2. Build 1-ring CSR + ~16-vertex BFS coarse clusters
	var adj: Array = []
	adj.resize(_num_verts)
	for i in _num_verts:
		adj[i] = {i: true}
	for fi in _num_faces:
		var a := indices[fi * 3]
		var b := indices[fi * 3 + 1]
		var c := indices[fi * 3 + 2]
		adj[a][b] = true; adj[a][c] = true
		adj[b][a] = true; adj[b][c] = true
		adj[c][a] = true; adj[c][b] = true

	var csr_row := PackedInt32Array()
	var csr_nbr := PackedInt32Array()
	csr_row.resize(_num_verts + 1)
	for i in _num_verts:
		csr_row[i] = csr_nbr.size()
		var keys: Array = adj[i].keys()
		keys.sort()
		for k in keys:
			csr_nbr.append(int(k))
	csr_row[_num_verts] = csr_nbr.size()

	var cluster_id := PackedInt32Array()
	cluster_id.resize(_num_verts)
	cluster_id.fill(-1)
	var c_sizes: Array[int] = []
	for seed in _num_verts:
		if cluster_id[seed] != -1:
			continue
		var cid := c_sizes.size()
		cluster_id[seed] = cid
		var q := [seed]
		var sz := 1
		var qh := 0
		while qh < q.size() and sz < 16:
			var u: int = q[qh]; qh += 1
			for e in range(csr_row[u], csr_row[u + 1]):
				var nb := csr_nbr[e]
				if cluster_id[nb] == -1 and sz < 16:
					cluster_id[nb] = cid
					q.append(nb)
					sz += 1
		c_sizes.append(sz)

	_num_clusters = c_sizes.size()
	var c_inv := PackedFloat32Array()
	c_inv.resize(_num_clusters)
	for c in _num_clusters:
		c_inv[c] = 1.0 / float(max(c_sizes[c], 1))

	# 3. Upload initial positions (vec4: xyz, mass) & pin flags (vertex color R > 0.5)
	var pos4 := PackedFloat32Array()
	pos4.resize(_num_verts * 4)
	_pinned_flags = PackedFloat32Array()
	_pinned_flags.resize(_num_verts)
	for i in _num_verts:
		var wp := target_mesh_instance.to_global(verts[i])
		pos4[i * 4 + 0] = wp.x; pos4[i * 4 + 1] = wp.y; pos4[i * 4 + 2] = wp.z; pos4[i * 4 + 3] = 0.0025
		var is_pin := (colors.size() == _num_verts and colors[i].r > 0.5)
		_pinned_flags[i] = 1.0 if is_pin else 0.0
		if is_pin and pin_bone_attachment != null:
			_pin_offsets.append({"idx": i, "local": pin_bone_attachment.to_local(wp)})

	_buffers["pos_curr"] = _rd.storage_buffer_create(pos4.size() * 4, pos4.to_byte_array())
	_buffers["csr_row"] = _rd.storage_buffer_create(csr_row.size() * 4, csr_row.to_byte_array())
	_buffers["csr_nbr"] = _rd.storage_buffer_create(csr_nbr.size() * 4, csr_nbr.to_byte_array())
	_buffers["cluster_id"] = _rd.storage_buffer_create(cluster_id.size() * 4, cluster_id.to_byte_array())
	_buffers["cluster_inv"] = _rd.storage_buffer_create(c_inv.size() * 4, c_inv.to_byte_array())

	# 4. Compile SPIR-V from bundled GLSL (or load precompiled Slang SPIR-V from shaders/slang/)
	var shader_file: RDShaderFile = load("res://addons/tinynedo/shaders/tiny_nedo_v2.glsl")
	if shader_file != null:
		var spirv := shader_file.get_spirv()
		_shader_rid = _rd.shader_create_from_spirv(spirv)
		_pipeline_rids["nedo"] = _rd.compute_pipeline_create(_shader_rid)

func _exit_tree() -> void:
	if _rd == null:
		return
	for rid in _pipeline_rids.values():
		_rd.free_rid(rid)
	if _shader_rid.is_valid():
		_rd.free_rid(_shader_rid)
	for rid in _buffers.values():
		_rd.free_rid(rid)
	_rd.free()
