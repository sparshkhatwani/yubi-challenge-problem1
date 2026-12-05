# AI Assistance Log

Real mistakes made by AI tools on this project. Each entry records what was
wrong, how it was found and the fix.

## Step 2: day counts and calendars

All three were found by reviewing the code after the first test run passed.

1. **`day_count` accepted any convention.** A value that was not a `DayCount`,
   such as the string `"30/360 US"`, fell through to the actual-days branch and
   returned a plausible wrong number. Fix: raise `TypeError`; test added.
2. **Weak ACT/ACT ICMA parity test.** It had dead code, and it clipped most
   random end dates to the period end, so partial periods were barely compared
   with QuantLib. Fix: draw both dates from inside the reference period.
3. **Unverified calendar coverage.** The US government bond calendar accepted
   years from 2000 but was only compared with QuantLib from 2004. Fix: coverage
   now starts at 2004.

## Step 3: term sheets and cash flows

1. **Test generated impossible inputs for the oracle.** The schedule parity test
   drew up to 360 coupon periods, so annual bonds reached before 1901, outside
   QuantLib's date range. The first test run failed. Fix: cap tenor at 40 years.
2. **Fixing on a holiday.** With `fixing_lag_days=0`, a floating coupon whose
   period started on a weekend asked for that day's rate, which does not exist.
   Found by review. Fix: roll the fixing date back to a business day; test added.
3. **Unchecked frequency on zero-coupon bonds.** `frequency=7` was accepted.
   Found by review. Fix: validate frequency for every coupon type; test added.
