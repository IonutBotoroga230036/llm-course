# Selling guide: LLM from Scratch (for Ionuț, not for buyers)

## 1. Which platform

**Don't use Lemon Squeezy.** Stripe is shutting it down on 31 March 2027, and new sign-ups already closed on 16 November 2026.

**Use Gumroad to start.** It has acted as merchant of record since January 2025, which means it collects and pays VAT and sales tax worldwide on your behalf. You don't need a VAT registration or a KVK number to start selling. Fees: about 10% + $0.50 per direct sale, plus card processing (roughly 13% all in on a €29 sale). Sales that come through Gumroad's own Discover marketplace cost a flat 30%. No monthly fee.

**Cheaper alternative: Payhip.** Lower fees on the free plan (check payhip.com/pricing, historically around 5% plus Stripe or PayPal processing), and it takes full responsibility for EU and UK VAT on digital products. It doesn't handle US state sales tax, which only matters at much higher volumes. Good switch once you sell regularly.

Fee figures come from third-party comparison sites (June 2026). Check the platforms' own pricing pages before you sign up.

## 2. Product structure

Create **two products**:

| Product | Price | Contents |
|---|---|---|
| Lesson 1: What is a language model? (free preview) | €0, "pay what you want" | `README.md`, `SETUP.md`, `data/`, `lessons/01_...ipynb`, `solutions/01_..._solutions.ipynb` |
| LLM from Scratch: Zero to Mini-GPT (full course) | €29 (launch price €19) | The whole `llm-from-scratch-beginner` folder |

The free product collects email addresses, since Gumroad asks for an email even at €0. Those emails are your first marketing list: you can message free-lesson takers when the full course or your next course launches.

**Why €29 and not €5:** after fees, €5 leaves you about €3.70. €29 leaves about €25. You'd need seven times more buyers at €5, and a low price also makes people assume low quality. Run €19 as a launch price for the first two weeks or first 20 buyers to get early reviews.

## 3. Gumroad setup, step by step

1. **Sign up** at gumroad.com with your email. Fill in your profile name (your own name builds trust; your consultancy name later).
2. **Payouts:** Settings > Payments. Add your payout method. Check which methods Gumroad offers for the Netherlands (international payouts often run through PayPal, which takes a small conversion fee). Payouts are weekly, with a $10 minimum.
3. **Create the free product:** New product > Digital product.
   - Name: "Lesson 1: What is a language model? (free)"
   - Price: 0, enable "Allow customers to pay what they want"
   - Upload `llm-from-scratch-lesson1-free.zip`
   - Cover image: 1280x720, dark background, title text (make it in Canva)
   - Description: use section 4 below, shortened
4. **Create the paid product** the same way at €29 and upload `llm-from-scratch-full.zip`.
5. **Discount code for the launch:** Product > Discount > create `LAUNCH` (€10 off, limited to 20 uses or 14 days).
6. **Test it yourself:** make a temporary 100% discount code, buy your own product, download the zip, unzip it on a clean folder and run Lesson 1 from the setup guide. Delete the code afterwards.
7. **Custom URL:** set short links like `yourname.gumroad.com/l/llm-scratch`.
8. **Updates later:** when you fix a typo or add a lesson, replace the file in the product. Gumroad lets you email all buyers that an update is available.

## 4. Product page text (draft, edit freely)

**Title:** LLM from Scratch: Zero to Mini-GPT

**Subtitle:** Build your own GPT in six hands-on Python notebooks. No PhD, no GPU, no magic.

**Body:**

ChatGPT, Claude and Gemini all run on the same core ideas. In this course you build every one of them yourself, from an empty notebook to a working transformer that writes Shakespeare-style text on your own laptop.

What you get:
- 6 Jupyter notebooks that take you step by step from "what is a language model?" to a full mini-GPT
- 24 homework tasks with automatic checks, so you know instantly when you got it right
- Worked solutions for every task
- A setup guide for Windows, Mac, Linux and Google Colab

You will build: a counting-based text generator, your first neural network, the BPE tokenizer used by GPT, a neural language model with embeddings, self-attention from scratch, and a full transformer you train yourself.

Who it's for: students, developers and curious people who know basic Python and want to really understand how LLMs work, not just use them.

About me: Ionuț Boțoroga, AI pre-master student at Radboud University, research assistant in brain-computer interfaces at the Donders Institute, BSc Applied Data Science & AI (cum laude).

Try Lesson 1 for free first: [link to free product]

## 5. Getting the first buyers

Building is the easy part. Selling is the work, so plan a few hours for this.

1. **LinkedIn post:** "I wrote a free lesson that explains how ChatGPT works, in 40 lines of Python." Show the bigram heatmap or the attention heatmap as the image. Link the free lesson, not the paid course.
2. **GitHub:** put Lesson 1 in a public repo with a nice README and a link to the full course. Developers search GitHub.
3. **Reddit:** r/learnmachinelearning and r/learnpython allow sharing resources if you're helpful and transparent about it being yours. Read each subreddit's rules first.
4. **Student channels:** Radboud and BUas study association groups, Discord servers for ML learners.
5. **Ask for feedback**, not just sales: the first 10 people who finish the free lesson tell you what to fix.

Track: free downloads, paid sales, and the conversion rate between them. A few percent of free takers buying is normal.

## 6. Taxes and admin (Netherlands)

- With Gumroad or Payhip as merchant of record, they handle VAT on each sale.
- The money you receive is still **income** that you declare in your yearly Dutch tax return. Small, occasional sales are usually declared as "resultaat uit overige werkzaamheden". If it grows into a steady business, register with the KVK, which fits naturally under your planned ZZP.
- I'm not a tax adviser. Check the exact treatment with the Belastingdienst or an accountant once sales become regular.

## 7. Launch checklist

- [ ] Run every notebook once more on your own laptop
- [ ] Make the two zip files (free and full)
- [ ] Create Gumroad account and payout method
- [ ] Make the cover image
- [ ] Create both products and the LAUNCH code
- [ ] Test purchase with a 100% code
- [ ] Publish the free lesson on GitHub
- [ ] Post on LinkedIn
- [ ] Share in 2 or 3 communities
- [ ] Collect feedback from the first users and fix issues
