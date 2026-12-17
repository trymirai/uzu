{
  pkgs,
  craneLib,
  metal-toolchain,
  macosMinVersionHook,
}:
craneLib.buildPackage {
  pname = "engine-uzu";
  src = pkgs.lib.fileset.toSource {
    root = ../../..;
    fileset = pkgs.lib.fileset.unions [
      (craneLib.fileset.cargoTomlAndLock ../../..)
      (craneLib.fileset.configToml ../../..)
      ../../../crates
      (craneLib.fileset.commonCargoSources ../../../apps/mirai-gui/desktop)
      (craneLib.fileset.commonCargoSources ./.)
      ../common-cpp/src
    ];
  };
  nativeBuildInputs = [pkgs.cmake pkgs.rustPlatform.bindgenHook metal-toolchain];
  buildInputs = [pkgs.apple-sdk_27 macosMinVersionHook];
  cargoExtraArgs = "-p benchmarks-uzu";
  doCheck = false;
  doNotPostBuildInstallCargoBinaries = true;
  installPhaseCommand = ''install -Dm755 target/release/engine-uzu "$out/bin/engine-uzu"'';
  meta.platforms = ["aarch64-darwin"];
}
