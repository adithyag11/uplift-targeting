# Who should get the email?

<p class="subtitle">Uplift targeting for the Men's and Women's email campaigns · Business report · 11 December 2026</p>

<div class="box" markdown="1">

**Summary**

1. **Both emails make customers buy.** In a randomised test on 64,000 customers, the Men's email
   raised the purchase rate from 0.57% to 1.25% (+0.68 percentage points) within two weeks. The
   Women's email raised it by +0.31 points. The Men's email had the larger effect overall and in
   17 of the 19 customer groups we checked; in the other two the gap is within the margin of error.
2. **The coupon, not the targeting, decides whether the campaign makes money.** At a 30% margin,
   a 15% coupon is paid by every emailed customer who buys, including those who would have bought
   anyway. With the coupon, the Women's email loses about $0.05 per email and the Men's email only
   just breaks even. Without it, both pay clearly: about $0.23 per Men's email and $0.10 per
   Women's email.
3. **Our models cannot yet pick out the customers the email persuades to buy.** On customers held
   back from all model building, the uplift models ranked buyers no better than a simple "likely
   buyers" score, and every comparison falls within the margin of error. Purchases are too rare
   (about 1 in 100 customers) for reliable person-level predictions.
4. **Recommendation: send the Men's email to the whole list, without a coupon (or 10% at most),
   and keep a random 10% of customers un-emailed to measure the effect.** Based on the experiment,
   this earns about **$14,900 extra profit per 64,000 customers** (95% interval $10,900 to
   $18,900), against about $1,000 with the planned 15% coupon. Re-test model-based targeting in
   that next campaign before relying on it.

</div>

**Assumptions used throughout** (agreed with the client; all can be changed in the app): margin
30% of order value, coupon 15% of order value, send cost ₹0.25 per email (about $0.003 at ₹84 to
the dollar), average order $115.27 (from the data). The data is in US dollars.

## 1. The question

A marketing email is worth sending to a customer only if it **changes** what they do. Customers
fall into four groups:

<div class="left" markdown="1">

| Group | Without the email | With the email | Worth emailing? |
| --- | --- | --- | --- |
| Persuadables | do not buy | buy | **Yes**: the only group that adds sales |
| Sure things | buy | buy | No: costs a send, and a coupon if one is offered |
| Lost causes | do not buy | do not buy | No: costs a send |
| Sleeping dogs | buy | do not buy | No: the email loses the sale |

</div>

The usual approach, a **response model**, ranks customers by how likely they are to buy if
emailed. It puts sure things at the top. An **uplift model** instead estimates how much the email
changes each customer's chance of buying, and tries to rank persuadables first.

**The data.** Kevin Hillstrom's public MineThatData experiment: 64,000 customers of a US apparel
retailer who had bought in the past year were split at random into three equal groups. One got a
Men's merchandise email, one a Women's merchandise email and one no email. Visits, purchases and
spend were tracked for two weeks. Because the groups were random, any difference between them is
caused by the email. We confirmed the groups are balanced: on every customer trait the largest
standardised difference is 0.016, far below the usual 0.1 warning level.

## 2. Did the emails work?

| Effect of the email (all 64,000 customers) | Men's email | Women's email |
| --- | --- | --- |
| Visited the website | +7.7 pts (7.0 to 8.3) | +4.5 pts (3.9 to 5.2) |
| Bought | +0.68 pts (0.50 to 0.86) | +0.31 pts (0.15 to 0.47) |
| Spend per customer | +$0.77 (0.49 to 1.05) | +$0.42 (0.17 to 0.68) |

Without an email, 10.6% of customers visited and 0.57% bought. Ranges are 95% confidence
intervals. All six effects are clearly above zero, and the Men's email beats the Women's on all
three outcomes (purchases: +0.37 points, 0.17 to 0.56).

<figure><img src="figures/ate_conversion.png"><figcaption>Figure 1. Extra purchases caused by
each email compared with no email, and the gap between the two emails (top row), in percentage
points with 95% intervals.</figcaption></figure>

**Does the effect differ between customer groups?** If it did, targeting could help. Purchase
uplift by group:

| Customer group | Men's email | Women's email |
| --- | --- | --- |
| Bought women's items before | +0.74 pts (0.49 to 0.99) | +0.51 pts (0.28 to 0.75) |
| Did not buy women's items before | +0.60 pts (0.34 to 0.86) | +0.06 pts (−0.15 to 0.28) |
| New customers (first purchase in last 12 months) | +0.74 pts (0.51 to 0.97) | +0.53 pts (0.31 to 0.74) |
| Existing customers | +0.62 pts (0.34 to 0.90) | +0.09 pts (−0.15 to 0.34) |
| Bought through several channels | +1.02 pts (0.42 to 1.61) | +0.71 pts (0.15 to 1.26) |
| Rural postcode | +0.53 pts (0.02 to 1.04) | +0.33 pts (−0.15 to 0.82) |

The Women's email works mainly on customers who already bought women's items and on new
customers. The Men's email works across the board. Of the 19 groups we checked (by past
purchases, channel, postcode type and past-year spend), the Women's email was ahead in only two
small groups: customers who spent $500 to $750 and those who spent over $1,000 in the past year.
There it led by 0.2 points, with ranges of ±0.7 points or more. **On this evidence the Men's
email should be the default for everyone.**

## 3. Can we pick out the persuadable customers?

We trained seven kinds of uplift model, from simple to advanced, on 70% of the customers. We
then tested them on the other 30% (19,200 customers), which played no part in building or
choosing the models. The measure is the **Qini score**: 0 means the ranking is no better than a
random order, and 1 means a perfect ranking. With 300 resamples of the test customers we put a
95% range on each score.

| Purchases: Qini score on test customers | Men's email | Women's email |
| --- | --- | --- |
| Best uplift model, chosen in advance (v2) | −0.040 (−0.169 to 0.068) | 0.081 (−0.041 to 0.192) |
| First version of the choice (v1) | −0.040 (−0.169 to 0.068) | 0.146 (0.025 to 0.277) |
| Response model ("likely buyers") | 0.027 (−0.089 to 0.154) | 0.096 (−0.024 to 0.227) |
| Random order | −0.019 | −0.031 |

<figure><img src="figures/qini_womens.png"><figcaption>Figure 2. Women's email: extra purchases
among test customers as more of them are emailed, highest score first. A useful model rises
steeply at the left and stays well above the dotted random line. All curves end at the same total
(everyone emailed); in between they cross repeatedly, and their ranges overlap.</figcaption></figure>

What this shows:

* **For purchases the signal is too weak.** Only about 1 in 100 customers buys, so the models
  cannot reliably separate persuadables from sure things. All the ranges overlap. The model chosen
  on training data did not hold up on new customers, for either campaign.
* **The Men's email ranking points the wrong way.** The 10% of customers the model rated *least*
  likely to be persuaded actually showed the largest effect of all ten groups (+2.2 points).
* **There is no reliable "do not email" group.** The models flag 1.4% of test customers, almost
  all in rural postcodes, as put off by the email. In fact the email raised their purchase rate
  (+1.6 points, range −1.6 to +4.9).
* **Website visits are more predictable.** Visits are 15 times more common than purchases. For
  the Women's email, an uplift model ranks visitors better than the response model (Qini 0.052
  against 0.021), and it wins in 99% of resamples. This could guide a traffic-driving campaign.
* **Who the models think is persuadable:** the top 10% by predicted uplift spent $505 in the past
  year (average $241), 89% had bought women's items (average 56%), 27% buy through several
  channels (average 12%), and few live in rural postcodes. These are pointers, not proven
  segments.

<div class="pagebreak"></div>

## 4. What it means for profit

The profit of emailing one customer is the extra margin from the purchases the email causes,
minus the coupon paid on all purchases by emailed customers, minus the send cost:

<p style="text-align:center">extra profit = uplift × order value × margin − coupon × order value × chance of buying − send cost</p>

The send cost (₹0.25) is tiny next to the coupon. At a 30% margin, the uplift each email needs in
order to pay for itself is:

| Coupon | Men's email: needs / achieves | Women's email: needs / achieves |
| --- | --- | --- |
| None | 0.009 pts / **0.68 pts** | 0.009 pts / **0.31 pts** |
| 10% | 0.43 pts / **0.68 pts** | 0.30 pts / 0.31 pts (break-even) |
| 15% (planned) | 0.64 pts / 0.68 pts (break-even) | 0.45 pts / 0.31 pts (**loss**) |
| 20% | 0.84 pts / 0.68 pts (**loss**) | 0.60 pts / 0.31 pts (**loss**) |

**Targeting strategies on the test customers** (planned 15% coupon, results scaled to 64,000
customers). Each strategy's share of customers to email was chosen on the training customers,
then checked on the test customers:

| Strategy | Share emailed | Extra profit | 95% range |
| --- | --- | --- | --- |
| Email by predicted uplift (v2 model) | 85% | −$4,872 | −$13,038 to $1,384 |
| Email likely buyers (response model) | 100% | −$891 | −$9,934 to $6,243 |
| Email everyone (both emails, as in the test) | 100% | −$2,231 | −$10,669 to $3,770 |

With the planned coupon no strategy reliably makes money. The uplift model's recommended 85%
share earns $2,641 *less* than simply emailing everyone (range −$6,694 to +$1,288), and the
likely-buyers ranking beats it in 98% of resamples.

<figure><img src="figures/coupon_profit.png"><figcaption>Figure 3. Extra profit per 64,000
customers on the test set at 30% margin, by coupon size. At 20% and above the best choice is to
email almost no one, so the targeted strategies fall to about zero.</figcaption></figure>

The coupon is the lever that matters. Without one, every strategy makes money: emailing everyone
earns about $10,200 and emailing likely buyers about $12,800 per 64,000 customers. A 10% coupon
still leaves every strategy in profit. At 15% and above, the coupon's cost overtakes the margin
on the extra sales.

<div class="pagebreak"></div>

## 5. Recommendation

1. **Drop the coupon, or keep it to 10% at most.** This is worth more than any targeting model.
   Per 64,000 customers, the Men's email earns about $14,900 with no coupon ($10,900 to $18,900),
   $5,600 with a 10% coupon ($1,600 to $9,600) and $1,000 with a 15% coupon (−$3,000 to +$5,000).
2. **Send the Men's email to the whole list.** It beat the Women's email overall and in almost
   every customer group, and each send costs only ₹0.25. Targeting a smaller share saves very little.
3. **Keep a random 10% of customers un-emailed** in every campaign. This keeps measuring what the
   email really adds. It also builds up the data that uplift models need: with several campaigns'
   worth of results, purchase-level targeting may become reliable.
4. **Re-test targeting before using it.** In the next campaign, split the list at random into
   two halves. In one half, email only the customers the uplift model recommends; in the other,
   email everyone. Keep the 10% un-emailed group in both, and compare profit per customer. The target list and app are ready for this. Start with
   the Women's email and website visits, where the models showed a real signal.
5. **Use uplift targeting where contacts are expensive.** For SMS, direct mail or call-centre
   outreach, the cost per contact is real and the same models (and the app's simulator, with the
   cost changed) can decide who is worth the spend.

**The app.** The Streamlit app has four pages: experiment results, model comparison, a targeting
simulator (margin, coupon, send cost and share emailed are all sliders), and a customer lookup
that shows the predicted uplift and recommended email for any customer profile. The simulator
exports a target list as CSV. With the planned 15% coupon, the current list recommends an email
for 47,471 of 64,000 customers (29,150 Men's, 18,321 Women's). Use it for the test in point 4,
not as a final list.

## 6. Limits of this analysis

* **The data is from 2008 and from a US retailer.** The method carries over to an Indian retailer
  today; the numbers do not. Re-run the pipeline on our own campaign data before acting on
  specific figures.
* **Purchases are rare.** With about 1% buying, per-customer estimates are noisy and the ranges
  above are wide. Profit figures on the test customers are scaled up from 19,200 customers.
* **The model choice was revised once.** The first choice (v1) was judged too noisy. A revised
  procedure (v2) was written down and committed before it was run, and both are reported here.
  The test customers have therefore been looked at twice, so the model results are slightly
  optimistic. The recommendation above relies on the randomised experiment, not on the models.
* **The economics are estimates.** Margin, coupon and send cost were agreed as realistic, not
  measured. The average order value ($115.27) is assumed to be the same for extra purchases. The
  app shows how the answer changes with each input.
* **One email, two weeks.** Longer-term effects, unsubscribes and the interaction with other
  campaigns were not measured.

<div class="pagebreak"></div>

## Appendix: how the numbers were produced

**Pipeline.** All code is in the project repository. `python run_pipeline.py` downloads and
validates the data, checks the randomisation, estimates the average effects, tunes and tests the
models, runs the profit simulator and writes every table, chart and the target list to
`artifacts/`. It takes about 11 minutes on a laptop, and a second run gives identical results.
`python scripts/build_report.py` rebuilds this report from those results, and an automated test
checks that the figures quoted here match them.

**Method in brief.**

* *Average effects:* difference in purchase (or visit, or spend) rates between each email group
  and the no-email group, with Welch 95% confidence intervals.
* *Models:* S-learner, T-learner, class transformation, uplift random forest, X-learner,
  DR-learner, and an average of all six. Each campaign is modelled against the no-email group.
* *Tuning and choice:* by cross-validated Qini score on the 70% training customers only
  (15 folds for purchases). The 30% test customers were used only to measure the final results.
* *Profit:* within each targeted group, purchases of emailed customers are compared with those of
  un-emailed customers, so the profit figures rest on observed outcomes, not on model predictions.
* *Scalability:* the two best model types were also run on 1.4 million rows of Criteo's public
  advertising experiment in about 80 seconds. The pattern was the same: a small edge over the
  response model for visits, none for purchases.

**Glossary.**

<div class="left" markdown="1">

| Term | Meaning |
| --- | --- |
| Percentage points (pts) | Difference between two percentages: 0.57% to 1.25% is +0.68 pts |
| Uplift | How much the email changes a customer's chance of buying |
| Response model | Predicts who will buy if emailed, whether or not the email is the reason |
| Qini score | How well a ranking puts persuadables first: 0 = random order, 1 = perfect |
| 95% range / interval | Range that would contain the true value in 95 out of 100 repeats |
| Test customers | The 30% of customers kept aside to check the models on data they had not seen |

</div>

<p class="small">Data: Hillstrom, K. (2008), MineThatData E-Mail Analytics and Data Mining
Challenge. Criteo: Diemert et al. (2018), A Large Scale Benchmark for Uplift Modeling.</p>
