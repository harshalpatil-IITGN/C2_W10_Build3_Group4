TEMPLATE: delete this line when you fill this file.

# Product requirements: support inbox triage for the bank

One page when filled. Cut words, never sections. Each section follows a letter of TRIAGE, the framework to think from the brief (our construction). Replace every line in angle brackets.

| Owner | Reviewed by | Version and date | Pull request |
|---|---|---|---|
| <Product and Field Owner> | <two teammates> | <v1, Mon 7 Dec> | <#n> |

## T: Task. The problem in the client's money

<Two or three sentences. What does the inbox cost the bank today, who pays that cost, and what decision does your system take on every message? Use the bank's cost model from the brief, and say which figures are invented for teaching.>About 40,000 customer messages reach the bank’s inbox each week. For each message, the router chooses one of seven desks or hands it to a human triage agent. The operations lead needs to know how often the router chooses the wrong desk and what those decisions cost under the project’s teaching cost model.

**Users and their journey.** <Name every person who touches a message: the customer, the triage agent, the queue agents, the fraud desk, the operations lead. Draw one message's journey with its decision points. A Mermaid flowchart renders on GitHub; replace the placeholders.>

```mermaid
flowchart LR
  A[<arrives>] --> B{<first decision>}
  B -- <yes> --> C[<who acts>]
  B -- <no> --> D{<next decision>}
```

## R: Risk. What each wrong call costs

| Wrong call | Who is hurt, and how | Cost in the client's model | Cost the model leaves out |
|---|---|---|---|
| Fraud message routed to a non-fraud queue | The customer waits while the card remains live. The receiving agent must involve the fraud desk. | ₹2,040 = ₹40 to reroute + ₹2,000 for delayed fraud handling | Possible customer loss while the card remains active |
| Ordinary message routed to the wrong queue | The receiving agent must forward it, delaying the customer's request. | ₹40 | Additional waiting time |
| Out-of-scope message automatically routed | A bank agent receives a request their queue cannot resolve. | ₹40 | Time the customer spends seeking help elsewhere |
| Clear banking message handed to a person | A triage agent reads it and selects the appropriate desk. | ₹12 | Extra waiting time before the right desk sees it |
## I: Inputs. What you have and what you lack

<Three bullets from docs/DATA_AUDIT.md: what the data is and where it comes from, its biggest weakness for an Indian bank, and how field sample B will test that weakness.>

## Scope and non-goals

- In scope: <...>
- Not in scope this week: <at least two things someone will ask for, written down now>

## Success measures linked to the client terms

| Client term | How we measure it | Our target on validation, with margin | Evidence file |
|---|---|---|---|
| Fraud messages auto-routed to a wrong queue | `client/accept.py` | <...> | `results/val/...json` |
| Out-of-scope messages auto-routed | | | |
| Misroutes among auto-routed messages | | | |
| Messages auto-routed | | | |
| Cost per 1,000 messages | | | |

<One sentence: why your validation target is stricter than the client's limit.>

## A: Alternatives. Eliminated one at a time, with a number

| Option | What it is | Evidence for | Evidence against | The deciding number | Verdict and date |
|---|---|---|---|---|---|
| Human review for every message | A person chooses the desk each time. | No automatic misroutes. | Every message needs manual review. | 0% automated; ₹12,000 per 1,000 messages. | Eliminated as a deployment option, 7 Dec. |
| Send every message to CARDS | Every message goes straight to the cards desk. | 100% automated. | Every fraud report goes to a desk that cannot freeze the card. | 100% of fraud reports go to the wrong desk. | Eliminated on fraud safety, 7 Dec. |
| Bank’s current keyword router | Check the seven rules in priority order. The first match wins. Empty input or no match goes to HUMAN. | Gives the team a reference for comparing later models. | Wording outside the rules can trigger a handoff or a wrong route. | Validation wrong-route rate pending in `results/val/keyword.json`. | Kept as the reference system, 7 Dec. |

## G: Guardrails. When the system refuses and hands over

<List each condition under which a message goes to a person, and the test that proves the rule fires. Include empty input and a message that is not about banking.>

## E: Evidence that would change the decision

<Write two or three kill criteria before you see results: results that would make you refuse to ship, each tied to a client term and the data set it is measured on.>

## Risks to the project this week

| Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|
| | | | | |
