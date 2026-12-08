import { useState } from "react";
import { useObservatory } from "@/context/ObservatoryContext";
import { exportJsonArtifact } from "@/lib/export";

interface VerifyResponse {
  manifest_source: string;
  experiment_id: string;
  verification: {
    status: "INTEGRITY VERIFIED" | "INTEGRITY CHECK FAILED";
    verified: boolean;
    checked_count: number;
    verified_count: number;
    schema_match: boolean;
    missing_artifacts: string[];
    mismatched_artifacts: Array<{ path: string; expected_sha256: string; actual_sha256: string }>;
    checked_utc: string;
  };
}

/**
 * PAGE 16 — EVIDENCE & PROVENANCE CENTRE
 * SHA-256 dataset/scaler/checkpoint/report fingerprints, tamper verification,
 * and reproducibility evidence bundle export.
 */
export function ProvenanceCentre() {
  const { data } = useObservatory();
  const [verifying, setVerifying] = useState(false);
  const [verifyRes, setVerifyRes] = useState<VerifyResponse | null>(null);
  const [verifyErr, setVerifyErr] = useState<string | null>(null);

  const manifest = (data?.researchAddons?.manifest ?? null) as Record<string, unknown> | null;
  const artifacts = (manifest?.artifacts ?? {}) as Record<string, { sha256: string; size_bytes: number }>;

  const handleVerify = async () => {
    setVerifying(true);
    setVerifyErr(null);
    try {
      const res = await fetch("/api/v1/provenance/verify", { method: "POST" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      setVerifyRes((await res.json()) as VerifyResponse);
    } catch (e: unknown) {
      setVerifyErr(
        e instanceof Error
          ? `Live hash verification requires FastAPI running (${e.message}).`
          : "Verification failed.",
      );
    } finally {
      setVerifying(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="mono-label text-[#65DDF5]">Page 16 · Cryptographic Reproducibility</p>
          <h1 className="font-display mt-1 text-3xl font-semibold tracking-tight text-[#DCEAF4]">
            EVIDENCE &amp; PROVENANCE CENTRE
          </h1>
          <p className="mt-1 text-sm text-[#7F97AE]">
            SHA-256 artifact-provenance and tamper-evidence verification for datasets, scalers, checkpoints, and generated reports.
          </p>
        </div>

        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={verifying}
            onClick={() => void handleVerify()}
            className="mono-label cursor-pointer border border-[#5EDAC0] bg-[#5EDAC0]/15 px-3 py-2 text-xs text-[#5EDAC0] hover:bg-[#5EDAC0]/25"
          >
            {verifying ? "VERIFYING HASHES…" : "VERIFY SHA-256 MANIFEST"}
          </button>
          {manifest && (
            <button
              type="button"
              onClick={() =>
                exportJsonArtifact("world_model_ids_reproducibility_bundle.json", {
                  manifest,
                  eval_summary: data?.evalData,
                  verification: verifyRes?.verification ?? null,
                })
              }
              className="mono-label cursor-pointer border border-[#65DDF5]/50 px-3 py-2 text-xs text-[#65DDF5] hover:bg-[#65DDF5]/10"
            >
              EXPORT REPRODUCIBILITY BUNDLE
            </button>
          )}
        </div>
      </div>

      {verifyErr && (
        <div role="alert" className="vault-panel border-[#F3BD68] p-4 text-xs text-[#F3BD68]">
          {verifyErr}
        </div>
      )}

      {verifyRes && (
        <div
          className={`vault-panel border-l-2 p-4 ${
            verifyRes.verification.verified ? "border-l-[#5EDAC0]" : "border-l-[#F17E86]"
          }`}
        >
          <p
            className={`font-display text-lg font-semibold ${
              verifyRes.verification.verified ? "text-[#5EDAC0]" : "text-[#F17E86]"
            }`}
          >
            {verifyRes.verification.status}
          </p>
          <p className="mt-1 font-mono-tabular text-xs text-[#9BB2C7]">
            Verified {verifyRes.verification.verified_count} / {verifyRes.verification.checked_count} fingerprinted artifacts · Schema match:{" "}
            {String(verifyRes.verification.schema_match)} · Checked UTC: {verifyRes.verification.checked_utc}
          </p>
          {verifyRes.verification.mismatched_artifacts.length > 0 && (
            <pre className="mt-2 overflow-x-auto text-[11px] text-[#F17E86]">
              {JSON.stringify(verifyRes.verification.mismatched_artifacts, null, 2)}
            </pre>
          )}
        </div>
      )}

      {manifest ? (
        <div className="vault-panel p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#1B2C3E] pb-3">
            <span className="mono-label text-[#65DDF5]">
              Manifest: {String(manifest.experiment_id)} ({String(manifest.feature_schema_version)})
            </span>
            <span className="font-mono-tabular text-[11px] text-[#7F97AE]">
              Python {String(manifest.python_version)} · Seed {String(manifest.seed)}
            </span>
          </div>

          <p className="mt-3 text-xs text-[#9BB2C7]">{String(manifest.provenance_note)}</p>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#1B2C3E] text-[#7F97AE]">
                  <th className="mono-label py-2 pr-3">Artifact Path</th>
                  <th className="mono-label py-2 px-2 text-right">Size (Bytes)</th>
                  <th className="mono-label py-2 pl-2">SHA-256 Digest</th>
                </tr>
              </thead>
              <tbody>
                {Object.entries(artifacts).map(([path, meta]) => (
                  <tr key={path} className="border-b border-[#1B2C3E]/50 font-mono-tabular">
                    <td className="py-2 pr-3 text-[#DCEAF4]">{path}</td>
                    <td className="py-2 px-2 text-right text-[#9BB2C7]">{meta.size_bytes.toLocaleString()}</td>
                    <td className="py-2 pl-2 text-[#65DDF5]">{meta.sha256}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      ) : (
        <div className="vault-panel p-5 text-xs text-[#7F97AE]">
          Run <code className="text-[#65DDF5]">python scripts/run_research_addons.py</code> and{" "}
          <code className="text-[#65DDF5]">python scripts/export_ui_data.py</code> to generate the SHA-256 provenance manifest.
        </div>
      )}
    </div>
  );
}
