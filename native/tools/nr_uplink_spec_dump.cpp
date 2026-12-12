// Copyright (c) 2026 Panos N. Alevizos
// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// Licensed under the PolyForm Noncommercial License 1.0.0:
// https://polyformproject.org/licenses/noncommercial/1.0.0
// Noncommercial use only; commercial use requires a separate licence from the author.

// Dump the native NR PUSCH transmit-side constants and geometry as JSON for
// an independent comparison against the 3GPP specification text
// (python/nr_spec_conformance.py). Nothing here is evaluated; the Python
// reference re-derives every value from TS 38.211/38.212/38.214.
//
// Usage: isac_nr_uplink_spec_dump <output.json>
#include "nr_mimo/nr_uplink.hpp"
#include "nr_mimo/mimo_detector.hpp"

#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace isac::mimo;
using namespace isac::mimo::nr;

namespace {

template <typename T>
void write_list(std::ostream& out, const std::vector<T>& values) {
    out << '[';
    for (std::size_t i = 0; i < values.size(); ++i) {
        out << (i ? "," : "") << +values[i];
    }
    out << ']';
}

void write_mcs(std::ostream& out, McsTable table, int entries) {
    out << '[';
    for (int index = 0; index < entries; ++index) {
        const auto mcs = standard_mcs(table, index);
        out << (index ? "," : "") << '[' << mcs.bits_per_symbol << ',' << mcs.rate_times_1024 << ']';
    }
    out << ']';
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: isac_nr_uplink_spec_dump <output.json>\n";
        return 2;
    }
    std::ofstream out(argv[1]);
    out.precision(17);
    out << "{\n";

    // Gold sequences, TS 38.211 5.2.1.
    out << "\"gold\":[";
    const std::uint32_t inits[]{1u, 0x1234u, 0x7fffffffu, (0x1234u << 15) + 42u};
    for (std::size_t i = 0; i < std::size(inits); ++i) {
        out << (i ? "," : "") << "{\"c_init\":" << inits[i] << ",\"bits\":";
        write_list(out, gold_sequence(inits[i], 4000));
        out << '}';
    }
    out << "],\n";

    // MCS tables, TS 38.214 Tables 5.1.3.1-1/-2 (reserved rows throw).
    out << "\"mcs_table1\":";
    write_mcs(out, McsTable::qam64, 29);
    out << ",\n\"mcs_table2\":";
    write_mcs(out, McsTable::qam256, 28);
    int reserved_rejected = 0;
    for (int index : {29, 30, 31}) {
        try { standard_mcs(McsTable::qam64, index); } catch (const std::invalid_argument&) { ++reserved_rejected; }
    }
    for (int index : {28, 29, 30, 31}) {
        try { standard_mcs(McsTable::qam256, index); } catch (const std::invalid_argument&) { ++reserved_rejected; }
    }
    out << ",\n\"mcs_reserved_rejected\":" << reserved_rejected << ",\n";

    // TBS, TS 38.214 6.1.4.2 / 5.1.3.2: every PRB count, DM-RS load and MCS.
    out << "\"tbs\":[";
    bool first = true;
    for (int prbs = 2; prbs <= 8; prbs += 2) {
        for (int dmrs : {2, 4, 8}) {
            for (int table = 1; table <= 2; ++table) {
                for (int index = 0; index < (table == 1 ? 29 : 28); ++index) {
                    UplinkAllocation allocation;
                    allocation.prbs = prbs;
                    allocation.dmrs_symbols = dmrs;
                    const auto mcs = standard_mcs(static_cast<McsTable>(table), index);
                    int tbs = -1;
                    try { tbs = transport_block_size(allocation, mcs); } catch (const std::invalid_argument&) {}
                    out << (first ? "" : ",") << '[' << prbs << ',' << dmrs << ',' << table << ',' << index
                        << ',' << allocation.data_re() << ',' << tbs << ']';
                    first = false;
                }
            }
        }
    }
    out << "],\n";

    // DM-RS pilots, TS 38.211 6.4.1.1 (rows: symbol-major REs; columns: ports).
    out << "\"dmrs\":[";
    struct DmrsCase { int carrier, first_prb, prbs, symbols, slot, numerology, id; std::size_t users; };
    const DmrsCase cases[]{
        {24, 10, 2, 2, 0, 1, 42, 16},  {24, 10, 2, 2, 13, 1, 42, 16}, {52, 0, 4, 2, 5, 1, 0, 16},
        {24, 10, 2, 4, 3, 1, 42, 32},  {24, 2, 8, 8, 19, 1, 1007, 64}, {66, 16, 4, 2, 39, 2, 513, 16}};
    for (std::size_t c = 0; c < std::size(cases); ++c) {
        UplinkAllocation allocation;
        allocation.carrier_prbs = cases[c].carrier;
        allocation.first_prb = cases[c].first_prb;
        allocation.prbs = cases[c].prbs;
        allocation.dmrs_symbols = cases[c].symbols;
        allocation.numerology = cases[c].numerology;
        allocation.dmrs_scrambling_id = cases[c].id;
        const auto pilots = dmrs_pilots(allocation, cases[c].users, cases[c].slot);
        out << (c ? "," : "") << "{\"carrier_prbs\":" << cases[c].carrier << ",\"first_prb\":" << cases[c].first_prb
            << ",\"prbs\":" << cases[c].prbs << ",\"dmrs_symbols\":" << cases[c].symbols
            << ",\"slot\":" << cases[c].slot << ",\"numerology\":" << cases[c].numerology
            << ",\"n_id\":" << cases[c].id << ",\"users\":" << cases[c].users << ",\"symbol_index\":[";
        for (int s = 0; s < cases[c].symbols; ++s) {
            out << (s ? "," : "") << allocation.dmrs_pair_symbol(s / 2) + s % 2;
        }
        out << "],\"re\":[";
        for (std::size_t row = 0; row < pilots.rows; ++row) {
            out << (row ? "," : "") << '[';
            for (std::size_t user = 0; user < pilots.columns; ++user) {
                out << (user ? "," : "") << pilots(row, user).real() << ',' << pilots(row, user).imag();
            }
            out << ']';
        }
        out << "]}";
    }
    out << "],\n";

    // Constellations, TS 38.211 5.1.3-5.1.6 (index = label, MSB first).
    out << "\"constellation\":{";
    for (int qm : {2, 4, 6, 8}) {
        const auto constellation = nr_constellation(qm);
        out << (qm == 2 ? "" : ",") << '"' << qm << "\":[";
        for (std::size_t label = 0; label < constellation.symbols.size(); ++label) {
            int recomposed = 0;
            for (int b = 0; b < qm; ++b) recomposed = 2 * recomposed + constellation.bit(label, b);
            if (recomposed != static_cast<int>(label)) throw std::runtime_error("label bit order");
            out << (label ? "," : "") << constellation.symbols[label].real() << ','
                << constellation.symbols[label].imag();
        }
        out << ']';
    }
    out << "},\n";

    // Code banks and one random-payload encoding per bank, TS 38.212 5-6.2.
    out << "\"banks\":[";
    struct BankCase { int prbs, dmrs, table, index; std::uint16_t rnti; };
    const BankCase banks[]{
        {2, 2, 1, 0, 0x1234}, {2, 2, 1, 13, 0x1235}, {2, 2, 1, 16, 0x1236}, {2, 2, 1, 28, 0x4321},
        {2, 4, 2, 19, 0x1234}, {4, 2, 1, 27, 0xffff}, {4, 8, 1, 9, 0x0001}, {6, 2, 1, 22, 0x2000},
        {4, 2, 2, 5, 0x1111}, {8, 8, 1, 20, 0x0777}, {2, 2, 2, 27, 0x1234}, {6, 4, 1, 4, 0x0abc}};
    std::mt19937_64 random(20261202);
    for (std::size_t b = 0; b < std::size(banks); ++b) {
        UplinkAllocation allocation;
        allocation.prbs = banks[b].prbs;
        allocation.dmrs_symbols = banks[b].dmrs;
        const auto table = static_cast<McsTable>(banks[b].table);
        const auto bank = make_user_bank(allocation, banks[b].index, banks[b].rnti, table);
        const auto& config = bank.encoder;
        const auto& profile = bank.profiles.at(0);
        std::vector<std::uint8_t> payload(bank.payload_bits / 8);
        for (auto& byte : payload) byte = static_cast<std::uint8_t>(random() & 0xff);
        isac::TransportEncoder encoder(config);
        const auto encoded = encoder.encode(payload.data(), payload.size());
        out << (b ? "," : "") << "{\"prbs\":" << banks[b].prbs << ",\"dmrs_symbols\":" << banks[b].dmrs
            << ",\"table\":" << banks[b].table << ",\"mcs\":" << banks[b].index << ",\"rnti\":" << banks[b].rnti
            << ",\"n_id\":" << allocation.data_scrambling_id << ",\"A\":" << bank.payload_bits
            << ",\"B\":" << config.B << ",\"K\":" << config.K << ",\"Z\":" << config.Z << ",\"C\":" << config.C
            << ",\"E\":" << config.E << ",\"qm\":" << config.qm << ",\"bg\":" << (config.mb == 46 ? 1 : 2)
            << ",\"crc_bits\":" << config.crc_bits << ",\"mapping\":";
        write_list(out, profile.mapping);
        out << ",\"scramble\":";
        write_list(out, profile.scramble);
        out << ",\"reference_transmission\":";
        write_list(out, profile.reference_transmission);
        out << ",\"payload\":";
        write_list(out, payload);
        out << ",\"mother_word\":";
        write_list(out, encoder.last_mother_word());
        out << ",\"encoded\":";
        write_list(out, encoded);
        out << '}';
    }
    out << "]\n}\n";
    if (!out) {
        std::cerr << "write failed\n";
        return 1;
    }
    std::cout << "wrote " << argv[1] << "\n";
    return 0;
}
