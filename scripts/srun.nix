{
  writeShellApplication,
  coreutils,
  direnv,
  git,
  jujutsu,
  openssh,
  rsync,
}:
writeShellApplication {
  name = "srun";
  runtimeInputs = [coreutils direnv git jujutsu openssh rsync];
  text = builtins.readFile ./srun;
}
