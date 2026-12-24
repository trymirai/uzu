{
  pkgs,
  pyproject-nix,
  uv2nix,
  pyproject-build-systems,
}: {
  projectRoot,
  name,
  overrides ? (_: _: {}),
}: let
  inherit (pkgs) lib;
  version = lib.versions.majorMinor (lib.trim (builtins.readFile ../.python-version));
  python = pkgs.${"python" + builtins.replaceStrings ["."] [""] version};

  # pyproject.nix keeps the first compatible wheel when only the macOS version
  # differs. Prefer the newest MLX builds supported by our deployment target.
  lock = lib.importTOML (projectRoot + "/uv.lock");
  preferNewerMLX = package:
    package
    // lib.optionalAttrs (builtins.elem package.name ["mlx" "mlx-metal"]) {
      wheels = lib.sort (a: b: lib.versionOlder (baseNameOf b.url) (baseNameOf a.url)) package.wheels;
    };
  workspace = uv2nix.lib.workspace.loadWorkspace {
    workspaceRoot = projectRoot;
    uvLock = lock // {package = map preferNewerMLX lock.package;};
  };
  stdenv =
    pkgs.stdenv
    // lib.optionalAttrs (lib.any (package: package.name == "mlx") lock.package) {
      targetPlatform =
        pkgs.stdenv.targetPlatform
        // {
          darwinSdkVersion = (lib.importTOML ../../../.config/platforms.toml).envs.MACOSX_DEPLOYMENT_TARGET;
        };
    };

  overlay = lib.composeManyExtensions [
    pyproject-build-systems.overlays.wheel
    (workspace.mkPyprojectOverlay {sourcePreference = "wheel";})
    (final: prev:
      {
        benchmarks-common = prev.benchmarks-common.overrideAttrs {
          postPatch = ''
            mkdir -p ../common-cpp
            cp -r ${../common-cpp/src} ../common-cpp/src
          '';
        };
      }
      // lib.optionalAttrs (prev ? mlx) {
        mlx-metal = prev.mlx-metal.overrideAttrs (old: {
          postFixup =
            (old.postFixup or "")
            + ''
              if ! grep -aq _nax "$out/${python.sitePackages}/mlx/lib/mlx.metallib"; then
                echo "mlx-metal is missing NAX kernels" >&2
                exit 1
              fi
            '';
        });
        # The MLX extension resolves its dylibs via @loader_path/lib and MTPLX
        # looks for the headers next to the resolved extension.
        mlx = prev.mlx.overrideAttrs (old: {
          postFixup =
            (old.postFixup or "")
            + ''
              ln -s ${final.mlx-metal}/${python.sitePackages}/mlx/{include,lib} "$out/${python.sitePackages}/mlx/"
            '';
        });
      })
    overrides
  ];
  pythonSet = (pkgs.callPackage pyproject-nix.build.packages {inherit python stdenv;}).overrideScope (final: prev:
    # WORKAROUND: uv2nix adds sandbox exceptions rejected by sandbox=true.
      lib.mapAttrs (
        _: package:
          if lib.isDerivation package
          then package.overrideAttrs {sandboxProfile = "";}
          else package
      ) (overlay final prev));
in
  pythonSet.mkVirtualEnv name workspace.deps.default
