# Does a five-judge rule actually need five judgments?

**Exploratory, after observing the panel results.** The [25-label study](results/summary.csv) found little evidence that using a learned monotone panel improves on selecting a single judge. Before interpreting the compute tradeoff, measure how often a five-vote rule can be evaluated exactly after seeing a subset of the votes. This check uses the same archived data. It changes neither the primary test nor the recommendation criterion.

## What a query costs

One unit is a judgment comparing one pair of answers by one model. A unit may require two scalar scores. Count every judgment equally. There is no measurement of runtimes, parameter costs or human labor. The one-time cost of identifying pilot disagreements still includes all five judges on all 588 pilot pairs. The outcome of interest is subsequent calls per new **pair**. Best-of-four evaluations can reuse model scores in ways that this count does not capture.

Every learned rule is known on all 32 possible five-vote inputs. A policy may return early only if **every** completion of the unobserved votes gives the same answer. Thus it never changes the learned verdict. Test against the full truth table, including combinations absent from the pilot and evaluation sets. Take query order from the pilot vote distribution alone, symmetrized over the two possible answer orders. Keep the same symmetry in evaluation. No evaluation votes or labels enter the order decision.

## Three ways to ask

1. Use the historical ranking as a fixed order. Skip a judge when flipping its answer cannot change the verdict for any remaining completion.
2. Enumerate all 120 fixed orders, with the same stopping and skipping. Pick the cheapest mean order on the unlabeled pilot votes. Tie by historical lexicographic order.
3. Learn a decision tree minimizing expected calls over pilot ballots, allowing earlier votes to change which judge comes next. At a partially observed state s, return zero additional cost if the verdict is fixed. Otherwise compute the minimum, over still-relevant judges j, of the number of pilot ballots matching s plus the summed optimal costs of both possible continuations. Break ties toward earlier rank. The recursion is on unnormalized counts, so even zero-frequency states have a well-defined action.

Compare trained policies on the evaluation ballots. The clairvoyant certificate (fewest revealing votes for the actual ballot) is an unattainable lower bound in general. Verify that no method violates it and that the learned tree is no worse on its training population than the best fixed order. Report cases where the advantage does not transfer. Prior work covers [stochastic Boolean function evaluation](https://arxiv.org/abs/1303.0726), [adaptive querying](https://arxiv.org/abs/2208.03810) and [stopping judge panels](https://arxiv.org/abs/2608.19802). This is an application.

## Fitting when several rules tie on the pilot sample

Use the original paired 4,096 draws and 25 labels for each of the 462 teams. Hold all rankings, votes and grouping fixed. Reproduce the saved masks when using the original tie order. Among equally accurate monotone rules, test preferring the smallest pilot decision-tree cost, then the original tie order. Compare to preferring a single judge if any one is tied for best, retaining the original order within each tier. Include the original monotone, six, single, majority and historically ranked rules. Report changes in held-out reference agreement and subsequent calls using the same source-group bootstrap as the original primary comparison. Count how frequently each rule is actually a single member. Expect lower cost and no clear accuracy improvement from minimizing call cost. A gain over original voting without a gain over the direct single does not warrant recommending the more complex procedure. No calibration or further optimization on these results.

## Roster and mechanism checks

Restrict to the previously ranked top 5, 6, 8 and all 11 members. Compare the original point estimates on all teams within each such set, including the unique top five. For the full roster, split the original paired gap between monotone and unrestricted rules according to whether the unconstrained result is already monotone, and whether the learned monotone rule delegates to one judge. Count beneficial and harmful changes on the same draws, including the size of each contribution. For the scrambled comparison, force the matched competitor to choose the same number of minority patterns as the learned monotone rule and maximize pilot accuracy under that constraint. This uses only the pilot, controls the amount of delegation, and keeps the same-size class check separate. Treat all differences as diagnostics on an inspected archive. No model training or new labels.
