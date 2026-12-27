use qec_compiler_verifier::{PlanarSurfaceCode, WeightPrecision, XorShift64};
use std::fs;
use std::path::Path;
use std::time::Instant;

fn main() {
    let distances = [3usize, 5, 7, 9];
    let p_rates = [0.005f64, 0.015, 0.030, 0.050];
    let shots = 40_000usize;

    let mut rows = Vec::new();
    for &d in &distances {
        let code = PlanarSurfaceCode::new(d);
        for &p in &p_rates {
            let mg64 = code.precompute_shortest_paths(&code.edge_weights(p, WeightPrecision::Fp64));
            let mg32 = code.precompute_shortest_paths(&code.edge_weights(p, WeightPrecision::Fp32));
            let mg8 = code.precompute_shortest_paths(&code.edge_weights(p, WeightPrecision::Int8));

            // Pre-generate syndromes so decoder timings isolate decoding latency cleanly.
            let mut rng =
                XorShift64::new(0xDEC0_DE00 ^ ((d as u64) << 16) ^ (p.to_bits() & 0xFFFF));
            let mut syndromes = Vec::with_capacity(shots);
            let mut parities = Vec::with_capacity(shots);
            let mut errs = vec![false; code.n_data];
            for _ in 0..shots {
                for q in 0..code.n_data {
                    errs[q] = rng.next_f64() < (p * code.noise_mult[q]).min(0.45);
                }
                let (syn, lpar) = code.extract_syndrome(&errs);
                syndromes.push(syn);
                parities.push(lpar);
            }

            // 1. Exact/DP MWPM FP64
            let t0 = Instant::now();
            let mut mwpm64_out = Vec::with_capacity(shots);
            let mut mwpm64_err = 0usize;
            for i in 0..shots {
                let pred = code.decode_mwpm_parity(&syndromes[i], &mg64);
                mwpm64_out.push(pred);
                if pred != parities[i] {
                    mwpm64_err += 1;
                }
            }
            let mwpm64_ns = t0.elapsed().as_nanos() as f64 / shots as f64;

            // 2. MWPM FP32 & INT8 decision agreement
            let mut fp32_err = 0usize;
            let mut fp32_disagree = 0usize;
            let mut int8_err = 0usize;
            let mut int8_disagree = 0usize;
            for i in 0..shots {
                let p32 = code.decode_mwpm_parity(&syndromes[i], &mg32);
                let p8 = code.decode_mwpm_parity(&syndromes[i], &mg8);
                if p32 != parities[i] {
                    fp32_err += 1;
                }
                if p32 != mwpm64_out[i] {
                    fp32_disagree += 1;
                }
                if p8 != parities[i] {
                    int8_err += 1;
                }
                if p8 != mwpm64_out[i] {
                    int8_disagree += 1;
                }
            }

            // 3. Union-Find peeling decoder
            let t1 = Instant::now();
            let mut uf_err = 0usize;
            for i in 0..shots {
                let pred = code.decode_union_find_parity(&syndromes[i]);
                if pred != parities[i] {
                    uf_err += 1;
                }
            }
            let uf_ns = t1.elapsed().as_nanos() as f64 / shots as f64;

            let row = format!(
                concat!(
                    "    {{\n",
                    "      \"d\": {}, \"n_data_qubits\": {}, \"p\": {:.4}, \"shots\": {},\n",
                    "      \"mwpm_fp64_logical_err_rate\": {:.6}, \"mwpm_fp64_ns_per_shot\": {:.1}, \"mwpm_fp64_mshots_per_sec\": {:.3},\n",
                    "      \"mwpm_fp32_logical_err_rate\": {:.6}, \"fp32_vs_fp64_agreement\": {:.6},\n",
                    "      \"mwpm_int8_logical_err_rate\": {:.6}, \"int8_vs_fp64_agreement\": {:.6},\n",
                    "      \"uf_logical_err_rate\": {:.6}, \"uf_ns_per_shot\": {:.1}, \"uf_mshots_per_sec\": {:.3}\n",
                    "    }}"
                ),
                d,
                code.n_data,
                p,
                shots,
                mwpm64_err as f64 / shots as f64,
                mwpm64_ns,
                1e3 / mwpm64_ns.max(1.0),
                fp32_err as f64 / shots as f64,
                1.0 - (fp32_disagree as f64 / shots as f64),
                int8_err as f64 / shots as f64,
                1.0 - (int8_disagree as f64 / shots as f64),
                uf_err as f64 / shots as f64,
                uf_ns,
                1e3 / uf_ns.max(1.0),
            );
            println!(
                "d={} (n={}) p={:.3} | MWPM-FP64 P_L={:.5} ({:.0} ns/shot) | INT8 agree={:.5} | UF P_L={:.5} ({:.0} ns/shot)",
                d,
                code.n_data,
                p,
                mwpm64_err as f64 / shots as f64,
                mwpm64_ns,
                1.0 - (int8_disagree as f64 / shots as f64),
                uf_err as f64 / shots as f64,
                uf_ns,
            );
            rows.push(row);
        }
    }

    let out_dir = Path::new("results");
    fs::create_dir_all(out_dir).expect("create results dir");
    let json = format!(
        "{{\n  \"benchmark\": \"rust_planar_surface_code_decoder\",\n  \"shots_per_point\": {},\n  \"points\": [\n{}\n  ]\n}}\n",
        shots,
        rows.join(",\n")
    );
    fs::write(out_dir.join("rust_surface_code_decoder.json"), json).expect("write json");
    println!("Wrote results/rust_surface_code_decoder.json");
}
