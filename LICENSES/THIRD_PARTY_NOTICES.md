# Third-party notices

These generated table components are used by the C++17 simulator (`native/`). Each keeps its own license. The release licenses in [../LICENSE.md](../LICENSE.md) do not apply to them.

| Component | Location | License | Use |
|---|---|---|---|
| NR LDPC base-graph shift tables (TS 38.212 Tables 5.3.2-2 (BG1) and 5.3.2-3 (BG2), transcribed) | `native/generated/nr_bg1_shifts.hpp`, `native/generated/nr_bg2_shifts.hpp` | MIT, Copyright (c) 2026 palev-88 | QC-LDPC encoder and decoder base graphs |
| TR 38.901 CDL-A/C/D and UMa NLOS table data, taken from NVIDIA Sionna's tables | `native/generated/nr_cdl_constants.hpp`, `native/generated/nr_cdl_a_uma_constants.hpp` | Apache-2.0, Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES | Cluster delays, powers and angles in the CDL and UMa channel models |

The 3GPP technical specifications cited in the report (TS 38.211, 38.212, 38.214 and TR 38.901) are the property of their owners. The report cites them; it does not reproduce them.
