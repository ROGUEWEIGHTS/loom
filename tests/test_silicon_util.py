# Depends on: __future__, unittest, loom.native.silicon_util.
# Provides: Unit tests for the zero-dependency Silicon Utility Belt Co-Processor (bitwise/hex, CIDR subnetting, calendar/timezones, SHA-256/CRC32/Base64, character counting/reversal, live regex + ReDoS & zero-false-trigger guards).
"""Unit tests for loom.native.silicon_util."""

from __future__ import annotations

import unittest

from loom.native.silicon_util import try_eval_util_trigger


class SiliconUtilTests(unittest.TestCase):
    def test_bitwise_and_base_conversions(self) -> None:
        r1 = try_eval_util_trigger("Bitwise: 0xDEADBEEF ^ 0xCAFEBABE =")
        self.assertIsNotNone(r1)
        self.assertEqual(r1.value, "0x14530451")

        r2 = try_eval_util_trigger("0b11010110 << 3 =")
        self.assertIsNotNone(r2)
        self.assertEqual(r2.value, "0b11010110000")

        r3 = try_eval_util_trigger("hex(65535) =")
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "0xFFFF")

        r4 = try_eval_util_trigger("popcount(0xDEADBEEF) =")
        self.assertIsNotNone(r4)
        self.assertEqual(r4.value, "24")

    def test_cidr_subnetting(self) -> None:
        r1 = try_eval_util_trigger("Is 192.168.14.77 in 192.168.12.0/22?")
        self.assertIsNotNone(r1)
        self.assertTrue(r1.value.startswith("YES"))

        r2 = try_eval_util_trigger("Is 192.168.16.1 in 192.168.12.0/22?")
        self.assertIsNotNone(r2)
        self.assertTrue(r2.value.startswith("NO"))

        r3 = try_eval_util_trigger("Subnet: 10.42.19.100/20 =")
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "network=10.42.16.0/20, broadcast=10.42.31.255, hosts=4094")

        r4 = try_eval_util_trigger("CIDR overlap: 10.0.0.0/24 and 10.0.0.128/25?")
        self.assertIsNotNone(r4)
        self.assertEqual(r4.value, "YES")

    def test_calendar_dates_and_timezones(self) -> None:
        r1 = try_eval_util_trigger("What day of the week was 1969-07-20?")
        self.assertIsNotNone(r1)
        self.assertEqual(r1.value, "Sunday")

        r2 = try_eval_util_trigger("How many days between 2024-02-28 and 2025-03-01?")
        self.assertIsNotNone(r2)
        self.assertEqual(r2.value, "367")

        r3 = try_eval_util_trigger("Date: 2024-02-27 + 5 days =")
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "2024-03-03")

        r4 = try_eval_util_trigger("Timezone: 2026-12-30 18:00 UTC to America/Los_Angeles =")
        self.assertIsNotNone(r4)
        self.assertEqual(r4.value, "2026-12-30 10:00 PST (UTC-08:00)")

    def test_hashing_base64_strings_and_regex(self) -> None:
        r1 = try_eval_util_trigger('sha256("hello") =')
        self.assertIsNotNone(r1)
        self.assertEqual(r1.value, "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824")

        r2 = try_eval_util_trigger('base64_encode("Loom-Core v1.5") =')
        self.assertIsNotNone(r2)
        self.assertEqual(r2.value, "TG9vbS1Db3JlIHYxLjU=")

        r3 = try_eval_util_trigger('base64_decode("TG9vbS1Db3JlIHYxLjU=") =')
        self.assertIsNotNone(r3)
        self.assertEqual(r3.value, "Loom-Core v1.5")

        r4 = try_eval_util_trigger("How many 'r' in 'strawberry'?")
        self.assertIsNotNone(r4)
        self.assertEqual(r4.value, "3")

        r5 = try_eval_util_trigger('String length of "antidisestablishmentarianism" =')
        self.assertIsNotNone(r5)
        self.assertEqual(r5.value, "28")

        r6 = try_eval_util_trigger('Reverse "stressed" =')
        self.assertIsNotNone(r6)
        self.assertEqual(r6.value, "desserts")

        r7 = try_eval_util_trigger('regex_findall(r"\\b\\d{3}-\\d{4}\\b", "Call 555-1234 or 999-8888") =')
        self.assertIsNotNone(r7)
        self.assertEqual(r7.value, "['555-1234', '999-8888']")

    def test_security_redos_and_zero_false_triggers(self) -> None:
        bad = [
            "2^10 =",
            'regex_match(r"(a+)+$", "aaaaaaaaaaaaaaaaaaaaaaaaaa!") =',
            "def count_r(s):\n    return s.count('r')\n",
            "SELECT * FROM users WHERE ip = '10.0.0.1';",
            "The quick brown fox jumped over the lazy dog.",
            '{"host": "10.0.0.1", "date": "2026-12-30"}',
        ]
        for p in bad:
            self.assertIsNone(try_eval_util_trigger(p), msg=f"Unexpected trigger on: {p!r}")

    def test_qa_error_guards_hex_add_and_unquoted_count(self) -> None:
        r_date = try_eval_util_trigger("What day of the week was 1900-02-29?")
        self.assertIsNotNone(r_date)
        self.assertEqual(r_date.kind, "invalid_date")
        self.assertIn("INVALID DATE", r_date.value)

        r_rx = try_eval_util_trigger('regex_findall(r"(", "abc") =')
        self.assertIsNotNone(r_rx)
        self.assertEqual(r_rx.kind, "invalid_regex")
        self.assertIn("INVALID REGEX", r_rx.value)

        r_hex = try_eval_util_trigger("0xFF + 0x10 =")
        self.assertIsNotNone(r_hex)
        self.assertEqual(r_hex.value, "0x10F")

        r_nl = try_eval_util_trigger("How many times does the letter r appear in strawberry?")
        self.assertIsNotNone(r_nl)
        self.assertEqual(r_nl.value, "3")


if __name__ == "__main__":
    unittest.main()
