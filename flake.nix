{
  description = "A high-performance inference engine for AI models";
  inputs = {
    nixpkgs.url = "github:nixos/nixpkgs/nixos-unstable";
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    crane.url = "github:ipetkov/crane";
    flake-utils.url = "github:numtide/flake-utils";
    pyproject-nix = {
      url = "github:pyproject-nix/pyproject.nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    uv2nix = {
      url = "github:pyproject-nix/uv2nix";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
    };
    pyproject-build-systems = {
      url = "github:pyproject-nix/build-system-pkgs";
      inputs.nixpkgs.follows = "nixpkgs";
      inputs.pyproject-nix.follows = "pyproject-nix";
      inputs.uv2nix.follows = "uv2nix";
    };
  };
  outputs = {
    nixpkgs,
    rust-overlay,
    crane,
    flake-utils,
    pyproject-nix,
    uv2nix,
    pyproject-build-systems,
    ...
  }:
    flake-utils.lib.eachSystem ["aarch64-darwin" "aarch64-linux" "x86_64-linux"] (
      system: let
        pkgs = import nixpkgs {
          inherit system;
          overlays = [(import rust-overlay)];
        };

        rustToolchainNixCC = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
        rustToolchainStableNixCC = pkgs.rust-bin.fromRustupToolchain (
          (builtins.fromTOML (builtins.readFile ./rust-toolchain.toml)).toolchain // {channel = "stable";}
        );
        rustToolchainsNixCC = {
          nightly = rustToolchainNixCC;
          stable = rustToolchainStableNixCC;
        };
        withoutNixCC = toolchain:
          toolchain.overrideAttrs (_: {
            depsHostHostPropagated = [];
            propagatedBuildInputs = [];
            depsTargetTargetPropagated = [];
          });
        rustupShim = import ./scripts/rustup-shim.nix pkgs;
        rustShimNixCC = rustupShim (rustToolchainsNixCC // {default = "nightly";});
        rustShimHostCC = rustupShim ((pkgs.lib.mapAttrs (_: withoutNixCC) rustToolchainsNixCC) // {default = "nightly";});
        craneLibNixCC = ((crane.mkLib pkgs).overrideToolchain rustToolchainNixCC).overrideScope (
          _: prev:
            pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
              # WORKAROUND: Short store names keep large Cargo closures below macOS's sandbox profile limit.
              downloadCargoPackage = args: (prev.downloadCargoPackage args).overrideAttrs {name = "crate";};
            }
        );

        metal-toolchain = import ./scripts/metal-toolchain.nix pkgs {
          build = "27B47";
          hash = "sha256-5vz4xjlXt6U6BTe8UIKC/FG+DQkm4L9m272GlMKC7As=";
        };

        shader-slang-env = with pkgs; let
          libenv =
            {
              darwin = "DYLD_FALLBACK_LIBRARY_PATH";
              linux = "LD_LIBRARY_PATH";
            }.${
              stdenv.hostPlatform.parsed.kernel.name
            };
        in
          makeSetupHook {
            name = "shader-slang-env";
            propagatedBuildInputs = [shader-slang];
          }
          (writeText "shader-slang-env.sh" ''
            export SLANG_INCLUDE_DIR="${lib.getDev shader-slang}/include"
            export SLANG_LIB_DIR="${lib.getLib shader-slang}/lib"
            addToSearchPath ${libenv} "${lib.getLib shader-slang}/lib"
          '');

        bindgen-env = with pkgs;
          makeSetupHook {name = "bindgen-env";}
          (writeText "bindgen-env.sh" ''
            export LIBCLANG_PATH="${lib.getLib libclang}/lib"
            export BINDGEN_EXTRA_CLANG_ARGS="-isystem ${lib.getDev glibc}/include"
          '');

        vulkan-env = with pkgs;
          makeSetupHook {name = "vulkan-env";}
          (writeText "vulkan-env.sh" ''
            addToSearchPath LD_LIBRARY_PATH "${lib.getLib vulkan-loader}/lib"
            export VK_ADD_LAYER_PATH="${vulkan-validation-layers}/share/vulkan/explicit_layer.d"
            export VK_ADD_DRIVER_FILES="${mesa}/share/vulkan/icd.d/lvp_icd.${stdenv.hostPlatform.parsed.cpu.name}.json"
          '');

        playwright-env = with pkgs;
          makeSetupHook {
            name = "playwright-env";
            propagatedBuildInputs = [playwright-driver playwright-driver.browsers-chromium];
          }
          (writeText "playwright-env.sh" ''
            export PLAYWRIGHT_BROWSERS_PATH="${playwright-driver.browsers-chromium}"
            export PLAYWRIGHT_DRIVER_PATH="${playwright-driver}"
            export PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD="1"
          '');

        platformEnvs = (builtins.fromTOML (builtins.readFile ./.config/platforms.toml)).envs;
        macosMinVersionHook = pkgs.darwinMinVersionHook platformEnvs.MACOSX_DEPLOYMENT_TARGET;
        hostToolchainBuildInputs = with pkgs;
          lib.optionals stdenv.hostPlatform.isLinux [alsa-lib] ++ lib.optionals stdenv.hostPlatform.isDarwin [macosMinVersionHook];
        nixToolchainBuildInputs = hostToolchainBuildInputs ++ (with pkgs; lib.optionals stdenv.hostPlatform.isDarwin [apple-sdk_27]);

        hostToolchainNativeBuildInputs = with pkgs; [cmake shader-slang-env] ++ (lib.optionals stdenv.hostPlatform.isLinux [pkg-config bindgen-env]);
        nixToolchainNativeBuildInputs = hostToolchainNativeBuildInputs ++ (with pkgs; lib.optionals stdenv.hostPlatform.isDarwin [metal-toolchain]);

        benchman = pkgs.writeShellApplication {
          name = "benchman";
          runtimeInputs = [pkgs.uv];
          text = ''
            if [[ -v _BENCHMAN_COMPLETE ]]; then
              installed="$(dirname "''${DIRENV_FILE:-}")/scripts/benchmarks/benchman/.venv/bin/benchman"
              [[ -x "$installed" ]] || exit 0
              PYTHONDONTWRITEBYTECODE=1 exec "$installed" "$@"
            fi
            root="$(dirname "''${DIRENV_FILE:?benchman runs in the uzu direnv}")"
            [[ "$PWD/" == "$root/"* ]] || { echo "benchman: $PWD is outside $root" >&2; exit 1; }
            exec uv run --project "$root/scripts/benchmarks/benchman" -- benchman "$@"
          '';
        };

        benchmanCompletions = pkgs.runCommand "benchman-completions" {} ''
          install -Dm644 ${./scripts/benchmarks/benchman/src/completion.zsh} $out/share/zsh/site-functions/_benchman
          install -Dm644 ${./scripts/benchmarks/benchman/src/completion.fish} $out/share/fish/vendor_completions.d/benchman.fish
        '';

        exportPerf = pkgs.writeShellApplication {
          name = "export_perf";
          runtimeInputs = [pkgs.uv];
          text = ''
            if [[ -v _EXPORT_PERF_COMPLETE ]]; then
              installed="$(dirname "''${DIRENV_FILE:-}")/scripts/benchmarks/export_perf/.venv/bin/export_perf"
              [[ -x "$installed" ]] || exit 0
              PYTHONDONTWRITEBYTECODE=1 exec "$installed" "$@"
            fi
            root="$(dirname "''${DIRENV_FILE:?export_perf runs in the uzu direnv}")"
            [[ "$PWD/" == "$root/"* ]] || { echo "export_perf: $PWD is outside $root" >&2; exit 1; }
            exec uv run --project "$root/scripts/benchmarks/export_perf" -- export_perf "$@"
          '';
        };

        exportPerfCompletions = pkgs.runCommand "export-perf-completions" {} ''
          install -Dm644 ${./scripts/benchmarks/export_perf/src/completion.zsh} $out/share/zsh/site-functions/_export_perf
          install -Dm644 ${./scripts/benchmarks/export_perf/src/completion.fish} $out/share/fish/vendor_completions.d/export_perf.fish
        '';

        # TensorFold checks its exact .zig-version when building the native engine.
        benchmarkZig = pkgs.zig_0_17.override {
          version = "0.17.0";
          hash = "sha256-dXy3DrGQHDpXCnr+Wi/1tPEktPm9bBDJQiQ/0VyiMaM=";
        };
        benchmarkDevshellPackages = with pkgs;
          [bash git curl gnumake ninja huggingface-cli prefect benchman benchmanCompletions exportPerf exportPerfCompletions]
          ++ lib.optionals stdenv.hostPlatform.isDarwin [benchmarkZig pkg-config libwebp];
        benchmarkDevshellEnvironment = {
          dontAddPythonPath = true;
        };

        commonDevshellPackages = with pkgs;
          [
            nil
            temurin-bin-27
            playwright-env
            uv
            maturin
            nodejs_26
            pnpm_12
            wasm-bindgen-cli_0_2_130 # Keep in sync with Cargo.toml.
            (pkgs.callPackage ./scripts/safetensors-explorer.nix {})
            (pkgs.callPackage ./scripts/urun.nix {})
            evcxr
            cargo-deny
            cargo-nextest
            cargo-hack
            cargo-expand
            samply
            cargo-flamegraph
            cargo-show-asm
            critcmp
          ]
          ++ (with pkgs; lib.optionals stdenv.hostPlatform.isLinux [vulkan-env vulkan-tools shaderc spirv-tools lldb])
          ++ (with pkgs;
            lib.optionals stdenv.hostPlatform.isDarwin [
              (pkgs.callPackage ./scripts/cargo-instruments.nix {})
              tuist
            ]);
        hostToolchainDevshellPackages = commonDevshellPackages ++ benchmarkDevshellPackages ++ [rustShimHostCC];
        nixToolchainDevshellPackages = commonDevshellPackages ++ benchmarkDevshellPackages ++ [rustShimNixCC];

        mirai-cli = craneLibNixCC.buildPackage {
          pname = "mirai-cli";
          src = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              (craneLibNixCC.fileset.cargoTomlAndLock ./.)
              (craneLibNixCC.fileset.configToml ./.)
              ./crates
              (craneLibNixCC.fileset.commonCargoSources ./apps/mirai-gui/desktop)
              (craneLibNixCC.fileset.commonCargoSources ./scripts/benchmarks/engine-uzu)
            ];
          };

          cargoExtraArgs = "-p cli";
          installPhaseCommand = ''
            mkdir -p $out/bin
            install -Dm755 target/release/cli $out/bin/mirai-cli
          '';

          buildInputs = nixToolchainBuildInputs;
          nativeBuildInputs = nixToolchainNativeBuildInputs ++ (with pkgs; lib.optionals stdenv.hostPlatform.isLinux [autoPatchelfHook]);
          runtimeDependencies = with pkgs; lib.optionals stdenv.hostPlatform.isLinux [vulkan-loader];

          doCheck = false;
        };
        benchmarks = import ./scripts/benchmarks {
          inherit pkgs benchmarkZig metal-toolchain macosMinVersionHook pyproject-nix uv2nix pyproject-build-systems;
          craneLib = craneLibNixCC;
        };
      in {
        formatter = pkgs.alejandra;

        packages = {
          inherit mirai-cli;
          default = mirai-cli;
        };

        legacyPackages = {inherit benchmarks;};

        devShells = {
          default = pkgs.mkShell ({
              buildInputs = nixToolchainBuildInputs;
              nativeBuildInputs = nixToolchainNativeBuildInputs;

              packages = nixToolchainDevshellPackages;
            }
            // benchmarkDevshellEnvironment);

          host-xcode = pkgs.mkShellNoCC ({
              buildInputs = hostToolchainBuildInputs;
              nativeBuildInputs = hostToolchainNativeBuildInputs;

              packages = hostToolchainDevshellPackages;

              shellHook = pkgs.lib.optionalString pkgs.stdenv.hostPlatform.isDarwin ''
                unset NIX_CFLAGS_COMPILE NIX_CFLAGS_LINK NIX_LDFLAGS
              '';

              TUIST_GENERATE_OPEN = "false";
            }
            // benchmarkDevshellEnvironment);
        };
      }
    );
}
