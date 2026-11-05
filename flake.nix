{
  description = "Development environment for the CLUE C++ and noise branch";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      # cpp/clue/apps/main_noise_script.cpp includes <bits/stdc++.h>, a GCC header,
      # so this branch only compiles with gcc; darwin is deliberately not offered.
      supportedSystems = [
        "aarch64-linux"
        "x86_64-linux"
      ];
      forAllSystems = nixpkgs.lib.genAttrs supportedSystems;
    in
    {
      devShells = forAllSystems (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};

          # pandas 1.5.3 publishes no wheels past CPython 3.11, which fixes the
          # interpreter for the whole pinned set in nix/requirements.txt.
          python = pkgs.python311;

          # Everything in ./.venv is a manylinux wheel that dlopens these at import
          # time (numpy wants libz, the qiskit/symengine/rustworkx extensions want
          # libstdc++). On NixOS nothing puts them on the loader path by default.
          wheelLibs = pkgs.lib.makeLibraryPath [
            pkgs.stdenv.cc.cc
            pkgs.zlib
          ];
        in
        {
          default = pkgs.mkShell {
            packages = [
              pkgs.cmake
              pkgs.ninja
              # the shellHook below clones the mqt-core submodule with it
              pkgs.git
              pkgs.just
              pkgs.uv
              python
            ];

            # mqt-core's cmake/ExternalDependencies.cmake declares nlohmann_json and
            # boost_multiprecision with FIND_PACKAGE_ARGS, so supplying them here keeps
            # FetchContent from downloading anything: the C++ build works offline.
            buildInputs = [
              pkgs.boost
              pkgs.nlohmann_json
            ];

            env.LD_LIBRARY_PATH = wheelLibs;

            shellHook = ''
              root="$(git rev-parse --show-toplevel 2>/dev/null || pwd)"

              # cpp/clue/CMakeLists.txt aborts if this is missing, and cloning it is the
              # one step that needs the network besides the venv below.
              if [ ! -f "$root/cpp/clue/extern/mqt-core/CMakeLists.txt" ]; then
                echo "clue: cloning the mqt-core submodule..."
                git -C "$root" submodule update --init --recursive
              fi

              # tests/quantum and clue/qiskit.py need the pre-1.0 Qiskit API plus
              # mqt.bench and mqt.ddsim, none of which nixpkgs carries, so the Python
              # side is a venv pinned by nix/requirements.txt. Rebuilt whenever that
              # lock file changes; `just relock` regenerates it.
              venv="$root/.venv"
              lock="$root/nix/requirements.txt"
              stamp="$venv/.requirements-sha256"
              want="$(sha256sum "$lock" | cut -d' ' -f1)"
              if [ ! -x "$venv/bin/python" ] || [ "$(cat "$stamp" 2>/dev/null)" != "$want" ]; then
                echo "clue: installing the pinned Python environment into ./.venv (first run downloads ~1GB)..."
                # Build isolation is off because several of these sdists have a setup.py
                # that imports pkg_resources without declaring setuptools; they build
                # against the setuptools seeded into the venv first, old enough to have it.
                if uv venv --clear --python "${python}/bin/python3.11" "$venv" \
                  && uv pip install --python "$venv/bin/python" --quiet setuptools==68.2.2 wheel \
                  && uv pip install --python "$venv/bin/python" --quiet --no-build-isolation -r "$lock"; then
                  echo "$want" > "$stamp"
                else
                  echo "clue: failed to install ./.venv; fix the error above and re-enter the shell." >&2
                fi
              fi

              export VIRTUAL_ENV="$venv"
              PATH="$venv/bin:$PATH"
              # The scripts in tests/quantum and tests/examples import clue, and
              # tests/examples also imports its sibling examples_data.
              export PYTHONPATH="$root''${PYTHONPATH:+:$PYTHONPATH}"
            '';
          };
        }
      );
    };
}
