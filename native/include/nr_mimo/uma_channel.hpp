// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.
#pragma once

/// @file uma_channel.hpp
/// 3GPP TR 38.901 UMa NLOS fast fading (clause 7.5, steps 1-11) for uplink
/// BS experiments. Frequencies are in Hz, delays in seconds, angles in degrees.
///
/// Scope, stated so it is not mistaken for the full system-level model:
/// - one independent drop per UE and call (no spatial consistency, no
///   inter-site correlation, no mobility);
/// - outdoor UEs at 1.5 m, uniform over a 120-degree sector annulus from 35 m
///   to 250 m around a 25 m BS; NLOS for every UE (no LOS probability);
/// - single co-polarized isotropic UE antenna, so arrival angles, XPR and
///   the UE-side coupling of rays do not affect the response;
/// - BS-side departure angles describe uplink arrival by reciprocity, as in
///   the CDL banks.
#include "nr_mimo/spatial_channel.hpp"

namespace isac::mimo {
// Links are written to bank.profiles[1]; bank.profiles[0] stays empty.
// bank.delay_prior is the population power-delay profile of this model at
// the given carrier (a fixed Monte Carlo average, independent of `seed`).
SpatialRayBank make_uma_nlos_bank(double carrier_hz, std::uint64_t seed, std::size_t users);
double uma_nlos_path_loss_db(double distance_2d, double carrier_hz);
} // namespace isac::mimo
