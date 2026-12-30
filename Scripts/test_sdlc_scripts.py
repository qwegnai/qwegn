#!/usr/bin/env python3
"""Unit tests for Scripts/lint_skills.py and Scripts/log_papercut.py."""
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_agx_codegen  # noqa: E402
import check_basis  # noqa: E402
import check_metallib_target  # noqa: E402
import lint_capability_seams  # noqa: E402
import lint_dead_code  # noqa: E402
import lint_kernels  # noqa: E402
import lint_metal_dispatches  # noqa: E402
import lint_package_dag  # noqa: E402
import lint_skills  # noqa: E402
import lint_style  # noqa: E402
import lint_test_determinism  # noqa: E402
import log_papercut  # noqa: E402
import render_homebrew_cask  # noqa: E402

VALID_SKILL = """---
name: sample-skill
description: "Use when verifying sample behavior."
metadata:
  internal: "true"
---

# Sample Skill

1. Run `python3 Scripts/lint_skills.py` to check hygiene.

## Error Recovery

| Failure | Fix |
| :--- | :--- |
| Lint error | Update frontmatter and re-check with `python3 Scripts/lint_skills.py` |
"""


class SkillLinterTests(unittest.TestCase):
    def _make_repo(self, root: Path, skill_text: str, name: str = "sample-skill") -> Path:
        (root / "Scripts").mkdir(parents=True, exist_ok=True)
        (root / "Scripts" / "lint_skills.py").write_text("# ok\n", encoding="utf-8")
        sdir = root / ".agents" / "skills" / name
        sdir.mkdir(parents=True, exist_ok=True)
        spath = sdir / "SKILL.md"
        spath.write_text(skill_text, encoding="utf-8")
        return spath

    def _run_lint(self, root: Path) -> tuple[int, str]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = lint_skills.main(["--repo-root", str(root), str(root / ".agents" / "skills")])
        return rc, buf.getvalue()

    def test_valid_skill_passes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root, VALID_SKILL)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 0, out)
            self.assertIn("0 violation(s)", out)

    def test_s1_missing_frontmatter_and_name_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._make_repo(root, "# No FM\n\n1. Run `make lint`\n")
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S1", out)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = VALID_SKILL.replace("name: sample-skill", "name: wrong-name")
            self._make_repo(root, bad)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S1 name 'wrong-name'", out)

    def test_s1_overlong_description(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            long_desc = "x" * 505
            bad = VALID_SKILL.replace("Use when verifying sample behavior.", long_desc)
            self._make_repo(root, bad)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S1 description", out)

    def test_s2_max_lines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = VALID_SKILL + ("\nline\n" * 130)
            self._make_repo(root, bad)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S2", out)

    def test_s3_missing_steps_or_command(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            no_cmd = VALID_SKILL.replace("`python3 Scripts/lint_skills.py`", "the linter")
            self._make_repo(root, no_cmd)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S3", out)

    def test_s4_missing_or_weak_error_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weak = VALID_SKILL.replace("Update frontmatter and re-check with `python3 Scripts/lint_skills.py`", "Try again")
            self._make_repo(root, weak)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S4 weak recovery", out)

    def test_s5_broken_link_and_missing_repo_path(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bad = VALID_SKILL + "\nSee [missing](./references/nope.md) and `Scripts/missing.py`.\n"
            self._make_repo(root, bad)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S5 broken relative link", out)
            self.assertIn("S5 missing repo path", out)

    def test_s6_forbids_mcp_json_and_s7_forbids_jinja(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            spath = self._make_repo(root, VALID_SKILL + "\n`{{ chat_template }}`\n")
            (spath.parent / ".mcp.json").write_text("{}", encoding="utf-8")
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S6", out)
            self.assertIn("S7", out)

    def test_s8_forbids_external_naming(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            legacy_tok = "la" + "ya_guard"
            self._make_repo(root, VALID_SKILL + f"\nCall `{legacy_tok}` first.\n")
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S8", out)

    def test_s9_internal_vs_public_skill_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            no_internal = VALID_SKILL.replace('metadata:\n  internal: "true"\n', "")
            self._make_repo(root, no_internal)
            rc, out = self._run_lint(root)
            self.assertEqual(rc, 1)
            self.assertIn("S9", out)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Scripts").mkdir(parents=True, exist_ok=True)
            (root / "Scripts" / "lint_skills.py").write_text("# ok\n", encoding="utf-8")
            pub = root / "skills" / "pub-skill"
            pub.mkdir(parents=True, exist_ok=True)
            public_skill = VALID_SKILL.replace("sample-skill", "pub-skill").replace(
                'metadata:\n  internal: "true"\n', ""
            )
            (pub / "SKILL.md").write_text(public_skill, encoding="utf-8")
            rc = lint_skills.main(["--repo-root", str(root), str(root / "skills")])
            self.assertEqual(rc, 0)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Scripts").mkdir(parents=True, exist_ok=True)
            (root / "Scripts" / "lint_skills.py").write_text("# ok\n", encoding="utf-8")
            nested = root / "skills" / "group" / "pub-skill"
            nested.mkdir(parents=True, exist_ok=True)
            (nested / "SKILL.md").write_text(VALID_SKILL.replace("sample-skill", "pub-skill"), encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lint_skills.main(["--repo-root", str(root), str(root / "skills")])
            self.assertEqual(rc, 1)
            self.assertIn("S9", buf.getvalue())


class PapercutTests(unittest.TestCase):
    def test_triage_empty_and_log_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pfile = Path(tmp) / "papercuts.jsonl"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = log_papercut.main(["triage", "--file", str(pfile)])
            self.assertEqual(rc, 0)
            self.assertIn("0 recorded", buf.getvalue())

            for idx in range(2):
                with redirect_stdout(io.StringIO()):
                    rc = log_papercut.main(
                        [
                            "log",
                            "--area",
                            "cli",
                            "--target",
                            "qwg run",
                            "--tried",
                            f"--max-new-tokens {idx}",
                            "--expected",
                            "cap output",
                            "--actual",
                            "unknown flag",
                            "--fix",
                            "use --max-tokens",
                            "--file",
                            str(pfile),
                        ]
                    )
                self.assertEqual(rc, 0)
            lines = pfile.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            rec = json.loads(lines[0])
            self.assertEqual(rec["target"], "qwg run")

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc = log_papercut.main(["triage", "--file", str(pfile), "--limit", "5"])
            self.assertEqual(rc, 0)
            self.assertIn("2 recorded", buf2.getvalue())
            self.assertIn("2x  [cli] qwg run", buf2.getvalue())


class CICacheAndDAGResilienceTests(unittest.TestCase):
    def test_compound_test_dependency_condition_parsed_for_all_branches(self) -> None:
        sample = '''
        let components: [(String, String)] = [
            ("QWRope", "QWRopeTests"), ("QWAttn", "QWAttnTests"), ("QWGDN", "QWGDNTests"),
        ]
        var targets: [Target] = [T("QWCore"), T("QWQuant", ["QWCore"])]
        for (mod, test) in components {
            var deps: [Target.Dependency] = [.byName(name: mod)]
            if mod == "QWRope" || mod == "QWAttn" || mod == "QWGDN" { deps.append(.byName(name: "QWQuant")) }
        }
        '''
        _, tests = lint_package_dag.parse_package_swift(sample)
        self.assertIn("QWQuant", tests["QWRopeTests"])
        self.assertIn("QWQuant", tests["QWAttnTests"])
        self.assertIn("QWQuant", tests["QWGDNTests"])

    def test_basis_cache_key_invalidates_on_any_metal_or_header_edit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mroot = root / "QWMetal"
            (mroot / "include").mkdir(parents=True)
            mtl = mroot / "sample.metal"
            hdr = mroot / "include" / "lut.metalh"
            script = root / "check_basis.py"
            mtl.write_text("kernel void k() {}\n", encoding="utf-8")
            hdr.write_text("constant float c = 1.0f;\n", encoding="utf-8")
            script.write_text("# v1\n", encoding="utf-8")
            cc = ["/usr/bin/true"]

            k1 = check_basis.compute_basis_cache_key(mroot, cc, script_path=script)
            # Touching an ignored .metallib output must NOT invalidate the source key.
            (mroot / "kernel.metallib").write_bytes(b"\x00\x01")
            self.assertEqual(k1, check_basis.compute_basis_cache_key(mroot, cc, script_path=script))
            # 1-byte header edit MUST invalidate immediately.
            hdr.write_text("constant float c = 2.0f;\n", encoding="utf-8")
            k2 = check_basis.compute_basis_cache_key(mroot, cc, script_path=script)
            self.assertNotEqual(k1, k2)
            # Script flag edit MUST invalidate immediately.
            script.write_text("# v2\n", encoding="utf-8")
            k3 = check_basis.compute_basis_cache_key(mroot, cc, script_path=script)
            self.assertNotEqual(k2, k3)

    def test_s11_public_surfaces_reject_internal_operator_paths(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = root / "assets"
            docs = root / "docs"
            assets.mkdir()
            docs.mkdir()
            clean_svg = assets / "clean.svg"
            clean_svg.write_text("<svg><text>EvalPlus · Inspect AI</text></svg>\n", encoding="utf-8")
            (docs / "open-source-standards.md").write_text("Rule: /Users/alice allowed here\n", encoding="utf-8")
            self.assertEqual(lint_style.check_public_surfaces((str(assets), str(docs))), [])

            bad_svg = assets / "bad.svg"
            bad_svg.write_text("<svg><text>~/Developer/ai/bench</text></svg>\n", encoding="utf-8")
            errs = lint_style.check_public_surfaces((str(assets), str(docs)))
            self.assertEqual(len(errs), 1)
            self.assertIn("S11 internal host/operator path forbidden", errs[0])

    def test_s12_public_svgs_reject_filter_and_paint_order(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            assets = Path(tmp) / "assets"
            assets.mkdir()
            (assets / "qwegn_ok.svg").write_text(
                '<svg viewBox="0 0 960 200"><text fill="#fff">OK</text></svg>\n', encoding="utf-8"
            )
            self.assertEqual(lint_style.check_public_surfaces((str(assets),)), [])
            (assets / "qwegn_bad.svg").write_text(
                '<svg><filter id="s"/><text paint-order="stroke">Bad</text></svg>\n', encoding="utf-8"
            )
            errs = lint_style.check_public_surfaces((str(assets),))
            self.assertEqual(len(errs), 1)
            self.assertIn("S12", errs[0])


class MetalGateTests(unittest.TestCase):
    def test_lint_metal_dispatches_safe_and_unsafe_patterns(self) -> None:
        safe_swift = """
        import Metal
        func encodeSafe(_ enc: any MTLComputeCommandEncoder, pso: any MTLComputePipelineState, n: Int) {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.dispatchCheckedThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                            threadsPerThreadgroup: MTLSize(width: pso.clampedSimdThreads(1024), height: 1, depth: 1),
                                            pipeline: pso)
            enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(256, n), height: 1, depth: 1))
        }
        """
        self.assertEqual(lint_metal_dispatches.check_swift_source(Path("Sources/Safe.swift"), safe_swift), [])

        unsafe_512 = """
        func bad512(_ enc: any MTLComputeCommandEncoder) {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        }
        """
        errs_512 = lint_metal_dispatches.check_swift_source(Path("Sources/Bad512.swift"), unsafe_512)
        self.assertEqual(len(errs_512), 1)
        self.assertIn("512 > 256", errs_512[0])

        unsafe_gqa = """
        func badGQA(_ enc: any MTLComputeCommandEncoder, gqaRatio: Int) {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64 * gqaRatio, height: 1, depth: 1))
        }
        """
        errs_gqa = lint_metal_dispatches.check_swift_source(Path("Sources/BadGQA.swift"), unsafe_gqa)
        self.assertEqual(len(errs_gqa), 1)
        self.assertIn("dynamic threadgroup width", errs_gqa[0])

        # Unrelated guard earlier in the same function must NOT whitelist subsequent unguarded dispatch.
        unrelated_guard = """
        func badLeak(_ enc: any MTLComputeCommandEncoder,
                     psoA: any MTLComputePipelineState,
                     psoB: any MTLComputePipelineState,
                     gqa: Int) {
            if psoA.effectiveMaxThreadsPerThreadgroup >= 256 {
                enc.setComputePipelineState(psoA)
            }
            enc.setComputePipelineState(psoB)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 64 * gqa, height: 1, depth: 1))
        }
        """
        errs_leak = lint_metal_dispatches.check_swift_source(Path("Sources/Leak.swift"), unrelated_guard)
        self.assertEqual(len(errs_leak), 1)
        self.assertIn("dynamic threadgroup width", errs_leak[0])

        # Guarding a variable name in funcA must NOT whitelist the same variable name in funcB.
        cross_func_leak = """
        func funcA(width: Int, pso: any MTLComputePipelineState) throws {
            guard width <= pso.effectiveMaxThreadsPerThreadgroup else { return }
        }
        func funcB(_ enc: any MTLComputeCommandEncoder, width: Int, pso: any MTLComputePipelineState) {
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
        }
        """
        errs_cross = lint_metal_dispatches.check_swift_source(Path("Sources/CrossFunc.swift"), cross_func_leak)
        self.assertEqual(len(errs_cross), 1)
        self.assertIn("dynamic threadgroup width", errs_cross[0])

    def test_parse_metallib_sections_splits_lo_and_hi_fc(self) -> None:
        sample = """
        Section {
          Name: FUNCTION_LIST
          Functions [
            Function {
              Name: k_lo
              PrivateMetadataOffset: 0x0
              ModuleOffset: 0x10
              ModuleSize: 0x20
            }
            Function {
              Name: k_hi
              PrivateMetadataOffset: 0x90
              ModuleOffset: 0x30
              ModuleSize: 0x40
            }
          ]
        }
        Section {
          Name: PUBLIC_METADATA
          PublicMetadata [
            PublicMetadata {
              DataSize: 0x10
            }
            PublicMetadata {
              DataSize: 0x20
              FunctionConstants [
                FunctionConstant {
                  Name: QW_FC_BITS
                  Type: METALLIB_UINT_DATA_TYPE (0x21)
                  Index: 3
                  Required: Yes
                }
              ]
            }
          ]
        }
        Section {
          Name: PRIVATE_METADATA
          Address: 0x100
          Size: 0x100
        }
        Section {
          Name: MODULE_LIST
          Address: 0x200
          Size: 0x200
          Offset: 0x200
        }
        """
        mod_off, priv_size, funcs = check_metallib_target.parse_metallib_sections(sample)
        self.assertEqual(mod_off, 0x200)
        self.assertEqual(priv_size, 0x100)
        self.assertEqual(len(funcs), 2)
        self.assertEqual(funcs[0].name, "k_lo")
        self.assertEqual(funcs[0].constants, ())
        self.assertEqual(funcs[1].name, "k_hi")
        self.assertGreaterEqual(funcs[1].priv_off, priv_size // 2)
        self.assertEqual(funcs[1].constants, (("QW_FC_BITS", "METALLIB_UINT_DATA_TYPE", 3),))
        spec = check_metallib_target.fc_specialization_entry(*funcs[1].constants[0])
        self.assertEqual(spec["value_type"], "ConstantUInt")
        self.assertEqual(spec["value"], {"data": 4})

    def test_effective_ceiling_calibrates_pre_xcode27_regs_and_preserves_tgmem(self) -> None:
        self.assertEqual(check_metallib_target.effective_ceiling(26, 48, 6164, True), (26, 48, 6164))
        self.assertEqual(check_metallib_target.effective_ceiling(26, 48, 6164, False), (42, 1024, 6164))
        self.assertEqual(check_metallib_target.effective_ceiling(120, 600, 9344, False), (128, 1200, 9344))

    def test_mpp_guard_rejects_plural_execution_simdgroups(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ok_src = (
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
                "#if __ENVIRONMENT_OS_VERSION_MIN_REQUIRED__ < 260200\n#error guard\n#endif\n"
                "// execution_simdgroups<4> inside comment is ignored\n"
                "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;\n"
            )
            (root / "ok.metal").write_text(ok_src, encoding="utf-8")
            self.assertEqual(check_metallib_target.check_mpp_source_guards(root), 1)
            (root / "bad.metal").write_text(
                ok_src + "mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<4>> bad;\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as ctx:
                check_metallib_target.check_mpp_source_guards(root)
            self.assertIn("execution_simdgroups<N>", str(ctx.exception))
            (root / "bad.metal").unlink()
            (root / "indirect.h").write_text(
                "using BadOp = mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroups<2>>;\n",
                encoding="utf-8",
            )
            with self.assertRaises(RuntimeError) as ctx2:
                check_metallib_target.check_mpp_source_guards(root)
            self.assertIn("indirect.h", str(ctx2.exception))

    def test_audit_agx_codegen_detects_56kib_tg_cliffs(self) -> None:
        stats = [
            check_metallib_target.KernelCodegenStats("k_ok", 64, 8, 0, 14336, 4096),
            check_metallib_target.KernelCodegenStats("k_over", 64, 8, 0, 14400, 4096),
            check_metallib_target.KernelCodegenStats("k_over2", 64, 8, 0, 19392, 4096),
        ]
        cliffs = audit_agx_codegen.find_near_tg_cliffs(stats)
        self.assertEqual([(c[0].name, c[1], c[2]) for c in cliffs], [("k_over", 14336, 64), ("k_over2", 19114, 278)])

    def test_per_module_tt_cache_hits_and_invalidates_only_changed_air(self) -> None:
        fn_a = check_metallib_target.MetallibFunc("k_a", 0, 0, 16, ())
        fn_b = check_metallib_target.MetallibFunc("k_b", 16, 16, 16, (("QW_FC_LOW_GPR", "BOOL", 241),))
        blob1 = b"A" * 16 + b"B" * 16
        blob2 = b"A" * 16 + b"C" * 16
        h1 = check_metallib_target.compute_fn_air_hashes(blob1, 0, [fn_a, fn_b])
        h2 = check_metallib_target.compute_fn_air_hashes(blob2, 0, [fn_a, fn_b])
        self.assertEqual(h1["k_a"], h2["k_a"])
        self.assertNotEqual(h1["k_b"], h2["k_b"])
        k_def = check_metallib_target.fn_tt_cache_key("applegpu_g15g", "15.0", None, "k_b", h1["k_b"])
        k_low = check_metallib_target.fn_tt_cache_key("applegpu_g15g", "15.0", {241: True}, "k_b", h1["k_b"])
        self.assertNotEqual(k_def, k_low)
        with tempfile.TemporaryDirectory() as tmp:
            cp = Path(tmp) / "tt_fn_v1_test.json"
            sample = {k_low: check_metallib_target.KernelCodegenStats("k_b", 56, 4, 0, 13252, 8192)}
            check_metallib_target.save_tt_fn_cache(cp, sample)
            loaded = check_metallib_target.load_tt_fn_cache(cp)
            self.assertEqual(loaded, sample)


class DeadCodeLinterTests(unittest.TestCase):
    def test_swift_dead_transitive_and_test_only_scoping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Sources" / "Core").mkdir(parents=True)
            (root / "Tests" / "CoreTests").mkdir(parents=True)
            (root / "Sources" / "Core" / "Live.swift").write_text(
                """
                public struct LiveType {
                    public func liveFn() -> Int { helperLive() }
                    private func helperLive() -> Int { 1 }
                    func testOnlyFn() -> Int { 2 }
                    func deadFn() -> Int { deadLeaf() }
                    private func deadLeaf() -> Int { 3 }
                    func validateMenuItem() -> Bool { true }
                }
                """,
                encoding="utf-8",
            )
            (root / "Sources" / "Core" / "Main.swift").write_text(
                "let x = LiveType().liveFn()\n",
                encoding="utf-8",
            )
            (root / "Tests" / "CoreTests" / "LiveTests.swift").write_text(
                "let t = LiveType().testOnlyFn()\n",
                encoding="utf-8",
            )
            res = lint_dead_code.scan_swift(root, check_test_only=True)
            dead_names = {(h["name"], h["reason"]) for h in res["dead_swift"]}
            test_only_names = {h["name"] for h in res["test_only_swift"]}
            self.assertIn(("deadFn", "direct"), dead_names)
            self.assertIn(("deadLeaf", "transitive-r2"), dead_names)
            # Path-scoped allowlist: unrelated validateMenuItem must still be flagged.
            self.assertIn(("validateMenuItem", "direct"), dead_names)
            self.assertNotIn("liveFn", {n for n, _ in dead_names})
            self.assertEqual(test_only_names, {"testOnlyFn"})

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lint_dead_code.main(["--repo-root", str(root), "--check-test-only", "--strict"])
            self.assertEqual(rc, 1)

    def test_webui_dead_js_and_dynamic_css_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            js_dir = root / "Sources/Apps/QWServer/Resources/js"
            css_dir = root / "Sources/Apps/QWServer/Resources/css"
            js_dir.mkdir(parents=True)
            css_dir.mkdir(parents=True)
            (root / "Sources/Apps/QWServer/Resources/index.html").write_text(
                "<div class='used' onclick='liveClick()'></div>", encoding="utf-8"
            )
            (js_dir / "app.js").write_text(
                "function liveClick() { return `md-h${1}`; }\nfunction deadHelper() { return 0; }\n",
                encoding="utf-8",
            )
            (css_dir / "app.css").write_text(
                ".used { color: red; }\n.md-h1 { font-size: 1rem; }\n.unused-cls { display: none; }\n",
                encoding="utf-8",
            )
            res = lint_dead_code.scan_webui(root, check_test_only=True)
            self.assertEqual([h["name"] for h in res["dead_js"]], ["deadHelper"])
            self.assertEqual([h["selector"] for h in res["dead_css"]], [".unused-cls"])


class PreflightScriptTests(unittest.TestCase):
    def test_bsd_ere_corunner_matching_and_engine_lock_refusal(self) -> None:
        import os
        import re
        import subprocess

        preflight_sh = Path(__file__).resolve().parent / "preflight.sh"
        script_txt = preflight_sh.read_text(encoding="utf-8")
        self.assertNotIn(r"(\s|$)", script_txt)
        m = re.search(r"pgrep -fl '([^']+)'", script_txt)
        self.assertIsNotNone(m)
        pat = m.group(1) if m else ""

        def bsd_match(cmd_line: str) -> bool:
            proc = subprocess.run(
                ["/usr/bin/grep", "-Eq", pat],
                input=cmd_line + "\n",
                text=True,
                check=False,
            )
            return proc.returncode == 0

        self.assertTrue(bsd_match("37508 /usr/local/bin/qwg serve /tmp/model --port 51186"))
        self.assertTrue(bsd_match("41002 /Applications/Xcode.app/Contents/Developer/usr/bin/xctest Tests"))
        self.assertTrue(bsd_match("68097 .venv/bin/python -m qwegn_gym.cli train --config run.yaml"))
        self.assertFalse(bsd_match("85688 /usr/local/libexec/qwg-smc-helper"))

        with tempfile.TemporaryDirectory() as tmp_home:
            lock_dir = Path(tmp_home) / ".qwg"
            lock_dir.mkdir(parents=True, exist_ok=True)
            (lock_dir / "qwg-engine.lock").write_text(f"{os.getpid()}\n", encoding="utf-8")
            env = os.environ.copy()
            env["HOME"] = tmp_home
            proc = subprocess.run(
                ["/bin/bash", str(preflight_sh), "--require-quiet-gpu"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 2, proc.stdout + proc.stderr)
            self.assertIn("engine_lock: held", proc.stdout)
            self.assertIn("gpu_idle:   NO", proc.stdout)


class TestDeterminismLinterTests(unittest.TestCase):
    def _run(self, source: str) -> tuple[int, str]:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            test_file = root / "Tests" / "SampleTests.swift"
            test_file.parent.mkdir(parents=True, exist_ok=True)
            test_file.write_text(source, encoding="utf-8")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = lint_test_determinism.main(["--repo-root", str(root)])
            return rc, buf.getvalue()

    def test_allows_polling_loops_clock_helper_and_annotated_stub(self) -> None:
        rc, out = self._run(
            """
            // Task.sleep(nanoseconds: 1) inside comment is ignored
            func testOk() async throws {
                await clock.sleep(10)
                while pending {
                    try await Task.sleep(nanoseconds: 1_000_000)
                }
                // lint:allow-sleep(test timeout helper)
                try await Task.sleep(nanoseconds: 50_000_000)
            }
            """
        )
        self.assertEqual(rc, 0, out)
        self.assertIn("0 violation(s)", out)

    def test_rejects_d1_bare_sleep_d2_bad_allow_and_d3_post_start(self) -> None:
        rc1, out1 = self._run("func t() async throws {\n  try await Task.sleep(nanoseconds: 10)\n}\n")
        self.assertEqual(rc1, 1)
        self.assertIn("D1", out1)

        rc2, out2 = self._run("// lint:allow-sleep()\nfunc t() { usleep(10) }\n")
        self.assertEqual(rc2, 1)
        self.assertIn("D2", out2)

        rc3, out3 = self._run("func t() async throws {\n  try server.start()\n  try await Task.sleep(nanoseconds: 50)\n}\n")
        self.assertEqual(rc3, 1)
        self.assertIn("D3", out3)


class CapabilitySeamsLinterTests(unittest.TestCase):
    def test_scans_foundation_flags_all_families_and_inkling2_while_allowing_qwpack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hal_file = root / "Sources" / "Foundation" / "QWHAL" / "Bad.swift"
            hal_file.parent.mkdir(parents=True, exist_ok=True)
            hal_file.write_text(
                "func f(d: QWModelDescriptor) -> Bool {\n"
                "  let a = d.family == .qwen38FlashNext\n"
                "  let b = .lfm3 == d.family\n"
                "  let c = descriptor.isInkling2\n"
                '  let okStr = "d.family == .qwen3Dense"\n'
                "  // d.isInkling2 in comment\n"
                "  return a || b || c || okStr.isEmpty\n"
                "}\n",
                encoding="utf-8",
            )
            pack_file = root / "Sources" / "Foundation" / "QWQuant" / "QWPack.swift"
            pack_file.parent.mkdir(parents=True, exist_ok=True)
            pack_file.write_text("let ok = desc.family == .gigachat4\n", encoding="utf-8")

            hits = lint_capability_seams.scan(root)
            self.assertEqual(len(hits), 3, hits)
            self.assertFalse(any("QWPack.swift" in h for h in hits), hits)


class DeadCodeHardeningTests(unittest.TestCase):
    def test_catches_static_let_ignores_scripts_and_bench_and_has_empty_seam_allowlist(self) -> None:
        self.assertEqual(lint_dead_code.AUDITED_TEST_SEAM_ALLOWLIST, set())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            core = root / "Sources" / "Foundation" / "QWCore" / "Sample.swift"
            core.parent.mkdir(parents=True, exist_ok=True)
            core.write_text(
                "enum E: String, CaseIterable { case a }\n"
                "struct S: Codable {\n"
                "  static let deadConst = 42\n"
                "  static func benchOnly() {}\n"
                "  static func scriptOnly() {}\n"
                "  enum CodingKeys: String, CodingKey { case x }\n"
                "}\n",
                encoding="utf-8",
            )
            bench = root / "Sources" / "Apps" / "QWBenchKernels" / "Bench.swift"
            bench.parent.mkdir(parents=True, exist_ok=True)
            bench.write_text("func runBench() { S.benchOnly() }\n", encoding="utf-8")
            script = root / "Scripts" / "tool.py"
            script.parent.mkdir(parents=True, exist_ok=True)
            script.write_text("print('scriptOnly')\n", encoding="utf-8")

            res = lint_dead_code.scan_swift(root, check_test_only=True)
            dead_names = {h["name"] for h in res["dead_swift"]}
            self.assertIn("deadConst", dead_names)
            self.assertIn("benchOnly", dead_names)
            self.assertIn("scriptOnly", dead_names)
            self.assertNotIn("CodingKeys", dead_names)


class MetalHeaderLinterTests(unittest.TestCase):
    def test_metalh_problems_catches_unincluded_header_and_unused_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inc = root / "Sources" / "QWMetal" / "include"
            inc.mkdir(parents=True, exist_ok=True)
            (inc / "used.metalh").write_text(
                "inline float live_fn(float x) { return x; }\n"
                "inline float orphan_fn(float x) { return x + 1.0f; }\n",
                encoding="utf-8",
            )
            (inc / "orphan.metalh").write_text("inline int unused_hdr() { return 0; }\n", encoding="utf-8")
            kfile = root / "Sources" / "QWMetal" / "k.metal"
            kfile.write_text('#include "include/used.metalh"\nkernel void k() { float y = live_fn(1.0f); }\n', encoding="utf-8")

            probs = lint_kernels.metalh_problems(root)
            self.assertEqual(len(probs), 3, probs)
            self.assertTrue(any("orphan.metalh" in p for p in probs))
            self.assertTrue(any("orphan_fn" in p for p in probs))
            self.assertTrue(any("unused_hdr" in p for p in probs))


class HomebrewCaskRendererTests(unittest.TestCase):
    def test_renders_from_checksums_and_rejects_invalid_inputs(self) -> None:
        digest = "a" * 64
        checksums = f"{digest}  Qwegn-0.51.1-macos-arm64.dmg\n{'b' * 64}  Qwegn-0.51.1-macos-arm64.pkg\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sums_path = root / "SHA256SUMS.txt"
            out_path = root / "Casks" / "qwegn.rb"
            sums_path.write_text(checksums, encoding="utf-8")
            rc = render_homebrew_cask.main([
                "--version", "v0.51.1", "--checksums", str(sums_path), "--output", str(out_path),
            ])
            self.assertEqual(rc, 0)
            body = out_path.read_text(encoding="utf-8")
            self.assertIn('version "0.51.1"', body)
            self.assertIn(f'sha256 "{digest}"', body)
            self.assertIn("depends_on arch: :arm64", body)
            self.assertIn("depends_on macos: :tahoe", body)
            self.assertIn('binary "#{appdir}/Qwegn.app/Contents/MacOS/qwg"', body)
            self.assertIn('binary "#{appdir}/Qwegn.app/Contents/MacOS/qwg-agent"', body)
            self.assertNotIn("verified:", body)
        with self.assertRaises(ValueError):
            render_homebrew_cask.render_cask("bad-version", digest)
        with self.assertRaises(ValueError):
            render_homebrew_cask.render_cask("0.51.1", "not-a-sha")
        with self.assertRaises(ValueError):
            render_homebrew_cask.parse_dmg_sha256("deadbeef  other.dmg\n", "0.51.1")

    def test_gate_scripts_enforce_bounded_gpu_parallelism_and_serial_tail(self) -> None:
        repo = Path(__file__).resolve().parent.parent
        mk = (repo / "Makefile").read_text(encoding="utf-8")
        ci = (repo / "Scripts" / "ci.sh").read_text(encoding="utf-8")
        mf = (repo / "Scripts" / "verify_m_family.sh").read_text(encoding="utf-8")
        for txt in (mk, ci):
            self.assertIn("QW_GPU_TEST_WORKERS", txt)
            self.assertIn("--parallel --num-workers", txt)
            self.assertIn("--skip QWMemorySemanticVaultTests", txt)
            self.assertIn("QWHALTests|QWAllocTests|QWStateTests|QWMemorySemanticVaultTests", txt)
        self.assertIn("swift build -c release\n", mk)
        self.assertIn("swift build -c release >", ci)
        self.assertIn("QW_M_FAMILY_WORKERS", mf)
        self.assertIn('--parallel --num-workers "$M_FAMILY_WORKERS"', mf)
        self.assertIn('--no-parallel \\\n  --filter "QWHALTests|QWStateTests"', mf)


if __name__ == "__main__":
    unittest.main()
