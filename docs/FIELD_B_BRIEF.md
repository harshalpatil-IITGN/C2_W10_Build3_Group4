# Field sample B: brief for people outside the team

Send this to friends, family, classmates or colleagues who are not on the project team. Target: at least 10 messages gathered by each team member, back by Tuesday 8 Dec evening.

## What we are doing

We are testing a program that reads messages sent to a bank's support inbox and decides which team should handle them. We need realistic messages written by real people, in their own words.

## What to write

Ten short messages, each as if you are writing to your own bank's support. Write the way you would really type it, including spelling slips, short forms, or Hindi/English mixing. Please cover a mix:

- 2 about a lost or stolen card, or a payment you do not recognise
- 2 about transfers, UPI, IMPS, NEFT or adding a payee
- 1 about card problems (PIN, activation, delivery, limits)
- 1 about fees, charges or refunds
- 1 about adding money to your account or card
- 1 about KYC, your address, mobile number or closing your account
- 1 about an ATM or cash withdrawal
- 1 that is **not** about banking at all (weather, food, a joke)

Some of your messages may be vague or fit two topics. That is fine and useful.

## Rules

1. Do not include real account numbers, card numbers, phone numbers, names, addresses, or any private details. Use made-up ones or leave them out.
2. Do not copy messages from the internet or from an AI tool. Your own words only.
3. Send them as plain text, one message per line, to the team's Product and Field Owner. Do not put your name on the messages.

## What we do with them (Product and Field Owner)

1. Remove any personal details that slipped in, and drop duplicates.
2. Save to `data/field_b.csv` with columns `id,text,label_1,label_2,queue`.
3. One member fills `label_1`; a different member fills `label_2` without looking at the first (using `client/queues.md` and its rule 3: label the queue that must act first, and any possible fraud is FRAUD). Valid labels: FRAUD, CARDS, CHARGES, TRANSFERS, TOPUPS, ACCOUNT, CASH, OUT_OF_SCOPE.
4. Settle disagreements by discussion; the agreed label goes in `queue`.
5. Run `python client/accept.py agree --file data/field_b.csv` and keep the output (agreement and kappa) for `results/field/` and the README.

Collection starts Mon 7 Dec; first labels Tue 8 Dec; second labels and scoring Wed 9 Dec. `data/field_b.csv` must not overlap training: run `python client/accept.py leaks ...` after adding it.
