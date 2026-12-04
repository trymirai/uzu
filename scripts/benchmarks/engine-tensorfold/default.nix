{
  benchmarkZig,
  fetchurl,
  native,
  sources,
  server,
}: let
  tokenizerArchive = fetchurl (builtins.fromJSON (builtins.readFile ./qwen4-tokenizer.json));
  engine = native {
    name = "tensorfold-native";
    src = sources.tensorfold;
    patches = [./patches/nix-sdk-paths.patch];
    nativeBuildInputs = [benchmarkZig];
    dontSetZigDefaultFlags = true;
    # WORKAROUND: TensorFold picks the Metal version from the host macOS; pin the one apple-sdk_26 supports.
    zigBuildFlags = ["native" "-Doptimize=ReleaseFast" "-Dmetal-std=metal4.0"];
    installPhase = ''
      install -Dm755 zig-out/native/bin/tensorfold-native "$out/bin/tensorfold-native"
      tar -xf ${tokenizerArchive} -C "$out" --strip-components=1 --wildcards '*/share/tensorfold/tokenizers/*'
    '';
  };
in
  server "engine-tensorfold" "tensorfold" {BENCHMARK_TENSORFOLD_BINARY = "${engine}/bin/tensorfold-native";}
