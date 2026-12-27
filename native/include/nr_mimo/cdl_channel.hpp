// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file cdl_channel.hpp
/// Static single-polarization CDL-A/C/D ensembles for BS uplink experiments.
/// Frequencies are in Hz, delays in seconds and distances in metres.
/// A group is one independent UE geometry per link. Each UE has one antenna.
/// A returned bank owns its rays and a fixed population power-delay prior;
/// the estimator can use the prior without seeing the realized ray phases.
#include "nr_mimo/spatial_channel.hpp"

namespace nr_mimo {
// Table for the NLOS profile (bank.profiles[1]); the LOS profile is always CDL-D.
enum class CdlNlosModel { c, a };
// Power-delay profile handed to the known-PDP estimator (bank.delay_prior):
// pooled = equal mixture of the CDL-D and NLOS tables (default); los / nlos =
// exactly the table that generates the slot (control experiment only).
enum class CdlDelayPrior { pooled, los, nlos };
// Static co-polarized CDL-C/D small-scale channels plus UMi path loss.
// This is not the complete spatially consistent 3GPP UMi system-level model.
// Each group contains one independent link per single-antenna UE. The default
// preserves the sixteen-user reference ensembles and their random sequences.
SpatialRayBank make_cdl_umi_bank(std::size_t groups,double carrier_hz,
                                double delay_spread_seconds,std::uint64_t seed,
                                std::size_t users=16,CdlNlosModel nlos=CdlNlosModel::c,
                                CdlDelayPrior prior=CdlDelayPrior::pooled);
double umi_path_loss_db(double distance_2d,double carrier_hz,bool line_of_sight);
} // namespace nr_mimo
