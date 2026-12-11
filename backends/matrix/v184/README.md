# V184 — projected representatives, final-only packing

Experimental exact engine, not a default route. V183 projects full A/B before discovering retained-axis equivalence; V184 discovers representatives directly through the exact support index and gathers only selected elements. The full input is range-validated before any result, including discarded coordinates. Original magnitude bounds remain conservative. Hash matches require exact equality; budget exhaustion remains safe. No change to the mathematical contract or old engines.

For active width k and representative counts m', n', input packing is k(m'+n') elements rather than k(m+n) plus any secondary representative copies. Indirect reads may cost more on dense or collision-heavy workloads; the full 42-route market decides whether this tradeoff is worthwhile. GCC/Clang normal + ASan/UBSan, GMP rectangular fixtures, packed element counters, and all 272 historical profiles are required. No SÜTLAÇ port.
