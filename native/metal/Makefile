CXX := clang++
CXXFLAGS := -std=c++17 -O3 -fobjc-arc -Wall -Wextra -Iinclude
LDFLAGS := -framework Metal -framework Foundation

all: bench_metal conformance_metal

bench_metal: src/tinynedo_metal.mm bench_metal.mm include/tinynedo_metal.h shaders/tiny_nedo_v2.metal
	$(CXX) $(CXXFLAGS) src/tinynedo_metal.mm bench_metal.mm $(LDFLAGS) -o bench_metal

# Cross-backend conformance results (scene packs come from `node conformance/pack_scenes.mjs`).
conformance_metal: src/tinynedo_metal.mm conformance_metal.mm include/tinynedo_metal.h ../../conformance/lib/tnpk.hpp
	$(CXX) $(CXXFLAGS) src/tinynedo_metal.mm conformance_metal.mm $(LDFLAGS) -o conformance_metal

conformance: conformance_metal
	./conformance_metal ../../conformance/out/packs ../../conformance/out/results ../../weights/tiny_nedo_v3_w32.f16.bin shaders/tiny_nedo_v2.metal

run: bench_metal
	./bench_metal ../../weights/tiny_nedo_v2_w32.f16.bin shaders/tiny_nedo_v2.metal metal_benchmark.json

clean:
	rm -f bench_metal conformance_metal
