# Changelog

## [0.71.0](https://github.com/aminry/decisio/compare/v0.70.0...v0.71.0) (2026-12-27)


### Features

* **tasks:** ways to make requests with several certified questions fast, and no repeated image warm-ups on vLLM ([#647](https://github.com/aminry/decisio/issues/647)) ([6586e67](https://github.com/aminry/decisio/commit/6586e67b44f58bb366e60e15d906e3d3623dbf08))


### Bug Fixes

* text abstention fitted on what is served, and a sign test for every abstention task ([#649](https://github.com/aminry/decisio/issues/649)) ([3fd2e01](https://github.com/aminry/decisio/commit/3fd2e0186547bafe53f4435d14f0525a54f21fbb))

## [0.70.0](https://github.com/aminry/decisio/compare/v0.69.0...v0.70.0) (2026-12-26)


### Features

* **serve:** abstention thresholds on requests with images, on a base that reads them itself ([f02d28c](https://github.com/aminry/decisio/commit/f02d28c60dfc149c1754c73d5ad287a1dc30c9e9))
* **serve:** Box questions on Qwen3.8-27B; refused on Qwen3.5-9B with 422 ([#642](https://github.com/aminry/decisio/issues/642)) ([60d64d1](https://github.com/aminry/decisio/commit/60d64d1554985c333e87004934ad746296e19749))

## [0.69.0](https://github.com/aminry/decisio/compare/v0.68.0...v0.69.0) (2026-12-26)


### Features

* the residual head on every Gemma 4 12B (FP8, and the Mac's text route) ([#638](https://github.com/aminry/decisio/issues/638)) ([2153427](https://github.com/aminry/decisio/commit/2153427dde8620f92412ea2b6523d30c2f0ba66c))

## [0.68.0](https://github.com/aminry/decisio/compare/v0.67.0...v0.68.0) (2026-12-26)


### Features

* the residual head on image tasks ([#636](https://github.com/aminry/decisio/issues/636)) ([fd03d2d](https://github.com/aminry/decisio/commit/fd03d2d82e28504463c49a9f890da42979ab3f8e))

## [0.67.0](https://github.com/aminry/decisio/compare/v0.66.0...v0.67.0) (2026-12-25)


### Features

* Teach and Certify for image requests ([#633](https://github.com/aminry/decisio/issues/633)) ([86bb3a1](https://github.com/aminry/decisio/commit/86bb3a1b46adfc198df16352e2fc18f4ffe515c6))

## [0.66.0](https://github.com/aminry/decisio/compare/v0.65.0...v0.66.0) (2026-12-25)


### Features

* serve qwen3.8-27b from tachara-ai/decisio-qwen3.8-27b ([#632](https://github.com/aminry/decisio/issues/632)) ([7d13180](https://github.com/aminry/decisio/commit/7d131806405cae721b5c4f79606efdf19a6a4922))

## [0.65.0](https://github.com/aminry/decisio/compare/v0.64.0...v0.65.0) (2026-12-23)


### Features

* monitoring: engine, latency, feature, hardware and vLLM metrics ([#627](https://github.com/aminry/decisio/issues/627)) ([faacf36](https://github.com/aminry/decisio/commit/faacf36d14b85c566270e5b2dfbd94e034788f00))

## [0.64.0](https://github.com/aminry/decisio/compare/v0.63.0...v0.64.0) (2026-12-18)


### Features

* Qwen3.5-9B and Qwen3.8-27B image bases ([#620](https://github.com/aminry/decisio/issues/620)) ([25ad3c0](https://github.com/aminry/decisio/commit/25ad3c018a82200cfd78a2b8e2bbcd3597489532))

## [0.63.0](https://github.com/aminry/decisio/compare/v0.62.0...v0.63.0) (2026-12-10)


### Features

* report task label confusions ([#615](https://github.com/aminry/decisio/issues/615)) ([0cbac63](https://github.com/aminry/decisio/commit/0cbac63e4e6938d867fa4b099cfaea44e3ed17ab))

## [0.62.0](https://github.com/aminry/decisio/compare/v0.61.0...v0.62.0) (2026-12-10)


### Features

* estimate labels needed for supported certificates ([#612](https://github.com/aminry/decisio/issues/612)) ([4dc9680](https://github.com/aminry/decisio/commit/4dc9680a64c470fb48c5e68ae61365ac436ade3a))
* refit task calibration from traffic labels ([#611](https://github.com/aminry/decisio/issues/611)) ([71e783e](https://github.com/aminry/decisio/commit/71e783efed6f2ae272ffa1b6ceca759f724538e1))

## [0.61.0](https://github.com/aminry/decisio/compare/v0.60.0...v0.61.0) (2026-12-06)


### Features

* add the tuned 31B repositories (FP8 and MLX 6-bit) to the registry and docs ([#606](https://github.com/aminry/decisio/issues/606)) ([c6f135d](https://github.com/aminry/decisio/commit/c6f135d21124899a158d43d5f80eb6082ed50c06))
* **serve:** calibrate tasks on the stock Gemma 4 31B ([83b0cd5](https://github.com/aminry/decisio/commit/83b0cd5a377c41dccba1b4d8b38c279a630351ee))

## [0.60.0](https://github.com/aminry/decisio/compare/v0.59.0...v0.60.0) (2026-12-02)


### Features

* **hub:** the tuned 4B on a Mac is served calibrated, Decisio-mini-4b-v1-mlx8-calibrated ([#589](https://github.com/aminry/decisio/issues/589)) ([8f56eb8](https://github.com/aminry/decisio/commit/8f56eb8f7462a2cb88e261b6edfed6fbbe94b6f1))
* **images:** Qwen3.5-4B image budget and Box questions, on vLLM and on a Mac ([#592](https://github.com/aminry/decisio/issues/592)) ([ecb99b3](https://github.com/aminry/decisio/commit/ecb99b33428c9920fd389152b1006f73f79dd0a1))

## [0.59.0](https://github.com/aminry/decisio/compare/v0.58.1...v0.59.0) (2026-11-30)


### Features

* **images:** Qwen3.5-4B reads images with --images on, on vLLM and on a Mac ([#586](https://github.com/aminry/decisio/issues/586)) ([5851b39](https://github.com/aminry/decisio/commit/5851b39a155bbaca14899708938e1bbfd8084046))

## [0.58.1](https://github.com/aminry/decisio/compare/v0.58.0...v0.58.1) (2026-11-30)


### Bug Fixes

* **hub:** the tuned 4B is Decisio-mini-4b-v1, its first names kept as aliases ([#584](https://github.com/aminry/decisio/issues/584)) ([d881047](https://github.com/aminry/decisio/commit/d8810476180db0ec9587ce2dc792c6a22061fd05))

## [0.58.0](https://github.com/aminry/decisio/compare/v0.57.0...v0.58.0) (2026-11-30)


### Features

* **mlx:** serve the tuned Qwen3.5-4B from an MLX conversion ([#582](https://github.com/aminry/decisio/issues/582)) ([627fe47](https://github.com/aminry/decisio/commit/627fe4735220083a2081dbb10dff7b9ca4733be1))

## [0.57.0](https://github.com/aminry/decisio/compare/v0.56.0...v0.57.0) (2026-11-30)


### Features

* **hub:** a full fine-tune of qwen3.5-4b as a tuned repository, and the tuned 4B pinned ([#581](https://github.com/aminry/decisio/issues/581)) ([2844f99](https://github.com/aminry/decisio/commit/2844f9953277b89729966fc8ad0bf525e0dd8668))
* **tasks:** a residual head on the 12B for choice tasks of three or more options ([2bf300d](https://github.com/aminry/decisio/commit/2bf300d7fd3e4c9f63f68fb421b9409275708376))


### Bug Fixes

* **serve:** handle oversized states with declared headers ([#577](https://github.com/aminry/decisio/issues/577)) ([8723abe](https://github.com/aminry/decisio/commit/8723abed7ef3830b5689ac4f577f6e449f32497b))
* **tasks:** a fast table fits when no option has five examples ([#579](https://github.com/aminry/decisio/issues/579)) ([680f8fe](https://github.com/aminry/decisio/commit/680f8fe1970fb146a12d2686148b6c1840a9a6e7))
* **tasks:** a fast table fits when no option has five examples, with as many folds as the commonest option has ([680f8fe](https://github.com/aminry/decisio/commit/680f8fe1970fb146a12d2686148b6c1840a9a6e7))

## [0.56.0](https://github.com/aminry/decisio/compare/v0.55.0...v0.56.0) (2026-11-23)


### ⚠ BREAKING CHANGES

* **serve:** Gemma 4 E4B is refused. Use --base qwen3.5-4b for the small model.

### Features

* **bench:** pair_check compares two servers' answers with the prefix cache in the same state per request ([#561](https://github.com/aminry/decisio/issues/561)) ([142d214](https://github.com/aminry/decisio/commit/142d21477879661102d80f70598195e200a387cc))
* **serve:** remove Gemma 4 E4B as a served base ([#572](https://github.com/aminry/decisio/issues/572)) ([56b94a4](https://github.com/aminry/decisio/commit/56b94a4e5df4d5cf5630e2944830df48043b5be9))
* **tasks:** erasing an answer of a traffic certificate's cohort recomputes the certificate ([#559](https://github.com/aminry/decisio/issues/559)) ([b4b0be9](https://github.com/aminry/decisio/commit/b4b0be9054e419c1f55ff46e42eb9dd3f38faf41))
* **tasks:** opt-in signed callback for the average-error marks of each closed window ([#566](https://github.com/aminry/decisio/issues/566)) ([26d81f9](https://github.com/aminry/decisio/commit/26d81f9ae424669dd6c79885fa5d384734fe510c))


### Bug Fixes

* **serve:** the image route lets Pillow parse only PNG, JPEG and WebP ([#568](https://github.com/aminry/decisio/issues/568)) ([ccc9991](https://github.com/aminry/decisio/commit/ccc9991f7d340b915350f0ad45a6d1b777b60d7e))
* **tasks:** an erase event keeps a keyed digest of the request id it erased, never the id ([#562](https://github.com/aminry/decisio/issues/562)) ([996f07f](https://github.com/aminry/decisio/commit/996f07f27a53e0a9b0ab2492761409d012d5e8bf))

## [0.55.0](https://github.com/aminry/decisio/compare/v0.54.0...v0.55.0) (2026-11-23)


### Features

* **tasks:** a per-day label budget, fit and evaluation roles, the certificate's closed cohort ([#544](https://github.com/aminry/decisio/issues/544)) ([8a4ee05](https://github.com/aminry/decisio/commit/8a4ee0576251ecf2574d0b543f63140be43241a0))
* **tasks:** certification from traffic labels, the default for tasks that take labels ([#555](https://github.com/aminry/decisio/issues/555)) ([90fbdc1](https://github.com/aminry/decisio/commit/90fbdc19710077951c9b6c5ff07a4b7e0c66048f))
* **tasks:** label erasure with purge, merged label logs, and label settings after registration ([#543](https://github.com/aminry/decisio/issues/543)) ([5564d7f](https://github.com/aminry/decisio/commit/5564d7fd15520b61d2d0574705ca9185e23fa435))
* **tasks:** label status per language, response rate and audit accuracy, and days to the label need ([#546](https://github.com/aminry/decisio/issues/546)) ([b5aee15](https://github.com/aminry/decisio/commit/b5aee15f104fb86a10648566a0f387d4bd7bc33e))
* **tasks:** labels from traffic across the replicas of a shared task store ([#542](https://github.com/aminry/decisio/issues/542)) ([82d7330](https://github.com/aminry/decisio/commit/82d7330eb1a8ea1311f40107e465a551053904fd))
* **tasks:** labels from traffic, opt-in at registration (one server) ([#541](https://github.com/aminry/decisio/issues/541)) ([bfe7c8e](https://github.com/aminry/decisio/commit/bfe7c8e946d537dcf925940832b3dcd33c869756))
* **tasks:** on the 12B, score tasks of 3 to 4 and of 10 or more levels get the evidence-averaged calibration; two-option choice tasks get no label review ([#549](https://github.com/aminry/decisio/issues/549)) ([188bd54](https://github.com/aminry/decisio/commit/188bd5409dbc34827efc71948e0f330ec072c0ca))
* **tasks:** opt-in average-error marks over windows of logged answers ([#556](https://github.com/aminry/decisio/issues/556)) ([67e90da](https://github.com/aminry/decisio/commit/67e90da4d6fbb0229dc74b4fd777c9ca8798f22f))
* **tasks:** the label monitor suspends certification when labelled certified answers show a rising error ([#548](https://github.com/aminry/decisio/issues/548)) ([d6606ff](https://github.com/aminry/decisio/commit/d6606ffedb40153fd47893302b6dd37c3e193607))
* **tasks:** the typical label slice at cold start, and labels for tasks with changing options ([#545](https://github.com/aminry/decisio/issues/545)) ([883207f](https://github.com/aminry/decisio/commit/883207fb9e63439021e5d75d05818424ab519f93))


### Bug Fixes

* **tasks:** a certified fast table is judged on whole-request time on the replica's own traffic, the table on against off ([#554](https://github.com/aminry/decisio/issues/554)) ([f4283b1](https://github.com/aminry/decisio/commit/f4283b12cbecb4054fa7f432fb8a663dfa10fa5f))
* **tasks:** a fast table under auto keeps the static student unless the encoder saves more than 10 points more ([#553](https://github.com/aminry/decisio/issues/553)) ([0737030](https://github.com/aminry/decisio/commit/07370309984775f97afc1ae0122866798106095c))
* **tasks:** an erased answer leaves the average-error marks, and windows keep no request id ([#558](https://github.com/aminry/decisio/issues/558)) ([be896d1](https://github.com/aminry/decisio/commit/be896d17bd05529d2ca124f38744cdf1b78d4a2e))

## [0.54.0](https://github.com/aminry/decisio/compare/v0.53.0...v0.54.0) (2026-11-22)


### ⚠ BREAKING CHANGES

* **serve:** --head-engine and --head-gpu-memory-utilization are removed; a server started with them refuses to start. Drop the flags.

### Features

* **serve:** --hf-device and --hf-dtype read a model through transformers on a card ([#535](https://github.com/aminry/decisio/issues/535)) ([f319d31](https://github.com/aminry/decisio/commit/f319d31a004955ac33afc420926c3d933116e030))
* **serve:** every base's intent head reads its hidden state in the question's own request ([#532](https://github.com/aminry/decisio/issues/532)) ([b872eb7](https://github.com/aminry/decisio/commit/b872eb7ef3c1e1d5f38937cd4add2c96bcb1507c))
* **serve:** two-engine mode (--head-engine) is removed ([#531](https://github.com/aminry/decisio/issues/531)) ([fc377bd](https://github.com/aminry/decisio/commit/fc377bdd585c0fda473b1a1732113bca8a78a9da))
* **tasks:** on the 12B, from 50 labelled examples a task's calibration fits its temperature and bias together ([#526](https://github.com/aminry/decisio/issues/526)) ([62d1490](https://github.com/aminry/decisio/commit/62d14903d0fe006c175617b88eaf5b93e54266c9))
* **tasks:** the Gemma 4 12B's intent head reads its hidden state in the question's own request ([#529](https://github.com/aminry/decisio/issues/529)) ([28dac26](https://github.com/aminry/decisio/commit/28dac26ad813a2a419a59614aca778fdbcab2041))


### Bug Fixes

* **tasks:** a yes/no head reads the served question in key order, and the debug hidden_lp follows ([#533](https://github.com/aminry/decisio/issues/533)) ([5d329a2](https://github.com/aminry/decisio/commit/5d329a20c65bb8863d9393c57ef305a3396be907))
* **tasks:** score questions fit no intent head ([#534](https://github.com/aminry/decisio/issues/534)) ([bd3e857](https://github.com/aminry/decisio/commit/bd3e857e803012155028700f9bd61e67949079c2))

## [0.53.0](https://github.com/aminry/decisio/compare/v0.52.0...v0.53.0) (2026-11-21)


### Features

* **tasks:** the registration response flags the labelled examples whose label looks wrong ([#525](https://github.com/aminry/decisio/issues/525)) ([21b4ea6](https://github.com/aminry/decisio/commit/21b4ea63863de646fd6fac4840aee806c1a0f134))


### Bug Fixes

* **serve:** a server stopped by SIGTERM stops its engine processes too ([#523](https://github.com/aminry/decisio/issues/523)) ([a0a600a](https://github.com/aminry/decisio/commit/a0a600a6063d9dd5948eb317c4516e2329eaea49))

## [0.52.0](https://github.com/aminry/decisio/compare/v0.51.1...v0.52.0) (2026-11-21)


### Bug Fixes

* **tasks:** a task's calibration is fitted and served on top of the temperature ([#518](https://github.com/aminry/decisio/issues/518)) ([2a02b75](https://github.com/aminry/decisio/commit/2a02b75cc5619ec61c341644b194ce71a9b5e065))


### Documentation

* the 0.52.0 upgrading note, with how to register tasks again and certify ([#520](https://github.com/aminry/decisio/issues/520)) ([2c2f35d](https://github.com/aminry/decisio/commit/2c2f35d03931f19caaed1b0f063332f56730b139))

## [0.51.1](https://github.com/aminry/decisio/compare/v0.51.0...v0.51.1) (2026-11-21)


### Bug Fixes

* **calculator:** the server's cascade reads its tagger again, and a failure it hides is logged ([#512](https://github.com/aminry/decisio/issues/512)) ([26b8f4b](https://github.com/aminry/decisio/commit/26b8f4b5687646b5282666b78a0c51d6e5b1ea31))


### Performance Improvements

* **calculator:** the cascade's gates compute the case's figures, the block and the document once per read ([#511](https://github.com/aminry/decisio/issues/511)) ([3154d1b](https://github.com/aminry/decisio/commit/3154d1b973d84bda8c21c49b82654eeb63c7821f))

## [0.51.0](https://github.com/aminry/decisio/compare/v0.50.2...v0.51.0) (2026-11-20)


### Features

* **calculator:** a date and time calculator (time-v1) ([#503](https://github.com/aminry/decisio/issues/503)) ([59d4662](https://github.com/aminry/decisio/commit/59d4662436e30fc822bc20af14b98f0e9db1c039))
* **calculator:** cascade reader with acceptance gates, opt-in in serving (rule reader stays the default) ([#491](https://github.com/aminry/decisio/issues/491)) ([3b89020](https://github.com/aminry/decisio/commit/3b8902075b45586c859cf3b6d2dde9430a57a176))
* **calculator:** consistency checks: figures the text states for the bill, read from the text, must reconcile with the case (switch: DECISIO_CASCADE_CONSISTENCY=0) ([ad9c265](https://github.com/aminry/decisio/commit/ad9c265abd677fd7113435bd5e4b766c9a4848ce))
* **calculator:** consistency checks: figures the text states must reconcile with the case ([#506](https://github.com/aminry/decisio/issues/506)) ([ad9c265](https://github.com/aminry/decisio/commit/ad9c265abd677fd7113435bd5e4b766c9a4848ce))
* **calculator:** the cascade reads "thirty-nine (39)" as one value, a credit by its magnitude, and leaves out a lone range end on a header line ([d572466](https://github.com/aminry/decisio/commit/d5724669a567f4a06242d6dffc32e21c1c4f8159))
* **calculator:** the cascade tagger reads long texts in windows and repairs split values before linking ([#493](https://github.com/aminry/decisio/issues/493)) ([d4d5b3b](https://github.com/aminry/decisio/commit/d4d5b3bc341ff5383dbdc12585b72b7c9bc33ca8))
* **calculator:** the cascade tagger votes one line family per span when decoding, and its link head trains on pairs across families ([d572466](https://github.com/aminry/decisio/commit/d5724669a567f4a06242d6dffc32e21c1c4f8159))
* **calculator:** the normalizer reads a time unit written out in full across column padding ("nearest 15    minutes"), so the rules reader and the cascade give a block for more states (a coverage change for setups with the calculator on); never a bare h, m or s, and never across a line or a column border ([d572466](https://github.com/aminry/decisio/commit/d5724669a567f4a06242d6dffc32e21c1c4f8159))
* **serve:** a tuned repository can turn on the calculator's cascade reader (defaults.calculator_reader) ([#498](https://github.com/aminry/decisio/issues/498)) ([28c2bcd](https://github.com/aminry/decisio/commit/28c2bcd4d5dac12249435c771d690264228b1753))
* **serve:** two small bases, qwen3.5-4b and gemma-4-e4b ([f50cfc5](https://github.com/aminry/decisio/commit/f50cfc51622c4f946752a0f08b01f2451cffbdea))
* **serve:** two small bases, qwen3.5-4b and gemma-4-e4b (the bases served before are detected as before) ([#494](https://github.com/aminry/decisio/issues/494)) ([f50cfc5](https://github.com/aminry/decisio/commit/f50cfc51622c4f946752a0f08b01f2451cffbdea))


### Bug Fixes

* **calculator:** a sentence about an earlier line no longer states a fee's tax side (refuse-only) ([#508](https://github.com/aminry/decisio/issues/508)) ([729153d](https://github.com/aminry/decisio/commit/729153dedd01b37f41530b0a8108c5c8745e0950))
* **calculator:** the cascade reads negation over its clause, catches equal entries read as one, billing times as sides, count nouns in labels ([#504](https://github.com/aminry/decisio/issues/504)) ([9272e34](https://github.com/aminry/decisio/commit/9272e34ad5083698d7bc0dbf0b5cada3acafc14d))
* **calculator:** the cascade refuses a rounding step whose sentence does not speak of rounding, a day-priced line whose count and day count are the same number, an adjustment the text says to add when read as a deduction, a label short of its heading line, and a fee or credit placed against the sentence that introduces its enumeration ([9d57593](https://github.com/aminry/decisio/commit/9d575938f559bf1f3c28a9b3c90d6f9b99877c7c))
* **calculator:** the cascade refuses five more misreadings (direction, label, tax side, unaccounted lines, table cells) ([#499](https://github.com/aminry/decisio/issues/499)) ([7ff5e87](https://github.com/aminry/decisio/commit/7ff5e8781bfe315f47ddfa5aa78cd5cff97368b3))
* **calculator:** the cascade refuses four more holes (a name as the only take-off word, a list read as every line, an adjustment's unstated tax side, a negated target) ([715427b](https://github.com/aminry/decisio/commit/715427b45e948de8b422b848897b93c264dacecb))
* **calculator:** the cascade refuses four more holes (take-off word, every-line lists, adjustment tax side, negated target) ([#502](https://github.com/aminry/decisio/issues/502)) ([715427b](https://github.com/aminry/decisio/commit/715427b45e948de8b422b848897b93c264dacecb))
* **calculator:** the cascade refuses seven more misreadings and reads sentences over wrapped lines ([#497](https://github.com/aminry/decisio/issues/497)) ([6fdd772](https://github.com/aminry/decisio/commit/6fdd7728aae5624804fe22fa8d25ce1195131e2e))
* **calculator:** the cascade's acceptance gates refuse a fee or credit whose side of the tax is stated in a following sentence, an added line the text takes off the bill, a label short of its heading or table cell, and an adjustment the text turns the other way; rule_forms no longer reads "added up" as rounding up ([d572466](https://github.com/aminry/decisio/commit/d5724669a567f4a06242d6dffc32e21c1c4f8159))
* **calculator:** time-v1 reads zone rules from the tzdata package ([#507](https://github.com/aminry/decisio/issues/507)) ([027b904](https://github.com/aminry/decisio/commit/027b9045ad89449ad16484ce65f63dd609748af1))


### Performance Improvements

* **calculator:** the cascade skips the tagger where no block is possible and overlaps its CPU work with the encoder ([#500](https://github.com/aminry/decisio/issues/500)) ([6c83b72](https://github.com/aminry/decisio/commit/6c83b723ac13a1888d286a63c48d1132c669bef5))
* **calculator:** the cascade tagger's decode runs its heads in a few batched calls (same decisions) ([9d57593](https://github.com/aminry/decisio/commit/9d575938f559bf1f3c28a9b3c90d6f9b99877c7c))
* **calculator:** the cascade's checks split each text into sentences once per read ([#501](https://github.com/aminry/decisio/issues/501)) ([ee5d8fe](https://github.com/aminry/decisio/commit/ee5d8fedcf2ca56f1887620afe2da93499cdcde3))
* **calculator:** with the cascade reader, the rule reader and time-v1 run while the tagger's encoder computes ([#510](https://github.com/aminry/decisio/issues/510)) ([9627c2f](https://github.com/aminry/decisio/commit/9627c2fa2b2bbc4228b865fcedad623a67041368))

## [0.50.2](https://github.com/aminry/decisio/compare/v0.50.1...v0.50.2) (2026-11-18)


### Bug Fixes

* **calculator:** no block for counts with a multiplier or a number word, or for a unit factor across kinds of unit ([#487](https://github.com/aminry/decisio/issues/487)) ([9b213e7](https://github.com/aminry/decisio/commit/9b213e7bb4d48be49b6f2df2bea3d0cc9d48aa55))

## [0.50.1](https://github.com/aminry/decisio/compare/v0.50.0...v0.50.1) (2026-11-18)


### Bug Fixes

* **hub:** a defaults key this decisio does not know is ignored with a warning, not refused ([#485](https://github.com/aminry/decisio/issues/485)) ([4d7865e](https://github.com/aminry/decisio/commit/4d7865ec0542711559afcf9f04979785ee725c9e))

## [0.50.0](https://github.com/aminry/decisio/compare/v0.49.0...v0.50.0) (2026-11-18)


### Features

* **calculator:** exact arithmetic support for decisions over numbers (opt-in per model) ([#480](https://github.com/aminry/decisio/issues/480)) ([8b1a8e3](https://github.com/aminry/decisio/commit/8b1a8e33afbbcac2cbdc5f6867f1667a479a1667))

## [0.49.0](https://github.com/aminry/decisio/compare/v0.48.0...v0.49.0) (2026-11-17)


### Features

* **serve:** header_questions, a client-declared question list for the header layout ([#470](https://github.com/aminry/decisio/issues/470)) ([a41e907](https://github.com/aminry/decisio/commit/a41e90763733c541a4e3115c9d69ee6ecc77670e))
* **serve:** say when the header layout reads a state again ([#469](https://github.com/aminry/decisio/issues/469)) ([d3dfd3f](https://github.com/aminry/decisio/commit/d3dfd3f03e25953af3ac35cbe1e2cebb0475ffd6))

## [0.48.0](https://github.com/aminry/decisio/compare/v0.47.0...v0.48.0) (2026-11-15)


### Features

* **hub:** GGUF files for llama.cpp's and Ollama's decision route (python -m decisio.hub_gguf) ([#461](https://github.com/aminry/decisio/issues/461)) ([9185ff4](https://github.com/aminry/decisio/commit/9185ff42982ee509d67d7645440b1d3359589ec7))
* **serve:** images on a Mac (--backend mlx --images on) ([#450](https://github.com/aminry/decisio/issues/450)) ([6ced186](https://github.com/aminry/decisio/commit/6ced186d0ed04c55a19316781120262c06192746))


### Bug Fixes

* **hub:** write the systemone template without \x escapes, so Ollama 0.40.4's llama.cpp loads it ([#463](https://github.com/aminry/decisio/issues/463)) ([0b8680f](https://github.com/aminry/decisio/commit/0b8680fa1c4be5eea1cf323c8aa013c07b56312d))

## [0.47.0](https://github.com/aminry/decisio/compare/v0.46.0...v0.47.0) (2026-11-15)


### Features

* **serve:** Box questions on the Gemma image route ([#449](https://github.com/aminry/decisio/issues/449)) ([b262749](https://github.com/aminry/decisio/commit/b262749eb3c4200d3ae8dc8487e35b109126ec66))
* **serve:** image defaults by base: Gemma 4 12B reads images at a 560-token budget, Gemma 4 31B at 280 with 1120 as an opt-in, and image answers on the 31B and on the Qwen route use fitted temperatures ([9f44a78](https://github.com/aminry/decisio/commit/9f44a78e5f9582059ffe7fea5b2ab31ee40b8ac1))
* **serve:** images on Gemma 4 (vLLM) ([#448](https://github.com/aminry/decisio/issues/448)) ([39b3b11](https://github.com/aminry/decisio/commit/39b3b112367ad5fa47c0749386b4547a0c5930bc))
* **serve:** the Qwen image route reads images at their places; the old layout (--image-prompt legacy) is deprecated ([#451](https://github.com/aminry/decisio/issues/451)) ([2a7c451](https://github.com/aminry/decisio/commit/2a7c45177089d7281fea844a15652967795ee627))


### Bug Fixes

* **serve:** a Gemma server with --images on starts again (the image warm-up carries its mark's tag) ([#452](https://github.com/aminry/decisio/issues/452)) ([85a4c9a](https://github.com/aminry/decisio/commit/85a4c9a859a2a8abcb2d6b9968c535309719e746))
* **serve:** answer a Box whose reply says no box with the whole image at confidence 0 ([#456](https://github.com/aminry/decisio/issues/456)) ([1b87dec](https://github.com/aminry/decisio/commit/1b87dec89d3b2bdc0c3128c46599a1216573e63c))
* **serve:** Gemma 4 31B takes image budget 1120; the window limit applies to a model without a vision encoder ([#457](https://github.com/aminry/decisio/issues/457)) ([223da1e](https://github.com/aminry/decisio/commit/223da1e94dbca8d2e7c81e0bf7154638f6f59ef1))
* **serve:** image uploads from client SDKs are accepted, and the image wire rules cover part content types, reference lengths, animated images and a 32 MiB request body ([052dfd0](https://github.com/aminry/decisio/commit/052dfd0db52ae3898328000cfc8545b38ed36be5))
* **serve:** load the --image-model engine at a pinned revision and check it before any engine is built ([#458](https://github.com/aminry/decisio/issues/458)) ([6ddb0bb](https://github.com/aminry/decisio/commit/6ddb0bba48a2c554384091d466293d6fa155bfb6))
* **serve:** read Box questions under the plain layout on any server ([2227856](https://github.com/aminry/decisio/commit/22278568e1b4db9a761b2fef54705c5fda096341))
* **serve:** refuse an image budget whose image block is longer than the sliding window ([d5368b3](https://github.com/aminry/decisio/commit/d5368b378a27edd68000f63668fa91ed0cf0a4db))
* **serve:** the 31B starts with --images on as documented (its multimodal class, without the head) ([#455](https://github.com/aminry/decisio/issues/455)) ([20a8367](https://github.com/aminry/decisio/commit/20a8367ce6249f36a625b197ec2049ec7ac97127))

## [0.46.0](https://github.com/aminry/decisio/compare/v0.45.0...v0.46.0) (2026-11-10)


### Features

* **serve:** a task's context, sent once at registration and read before every request's state ([#433](https://github.com/aminry/decisio/issues/433)) ([5b29527](https://github.com/aminry/decisio/commit/5b2952729d6dc2be7753b3f58368db33e4c1d0da))
* **serve:** yes/no fast tables with their own calibrated P(yes), a per-task saving bar (default 10%), and the yes/no monitor read before the commit rule on table paths ([#436](https://github.com/aminry/decisio/issues/436)) ([983797b](https://github.com/aminry/decisio/commit/983797bb83503a7af6e35244695db85b02ed9083))


### Bug Fixes

* **serve:** a certificate records the one order certification reads; a request of other orders says orders_changed ([#435](https://github.com/aminry/decisio/issues/435)) ([deee4f4](https://github.com/aminry/decisio/commit/deee4f4ed6ee17e551679f8e91d326442112bb73))
* **serve:** a replaced task's saved record is removed, and a restart serves the task registered last ([#437](https://github.com/aminry/decisio/issues/437)) ([c4f2661](https://github.com/aminry/decisio/commit/c4f26613ab3f3c8cdff70b0eb1d45b620ff2450c))
* **serve:** certified yes/no tasks: a live confidence monitor under the commit rule, and certification fields under another rendering ([#432](https://github.com/aminry/decisio/issues/432)) ([1b8a9d6](https://github.com/aminry/decisio/commit/1b8a9d6589d4d7030b1e883f25c6f8b43b73e9c9))
* **serve:** refuse a task context over the window before any model work, on every build ([#438](https://github.com/aminry/decisio/issues/438)) ([f1823dd](https://github.com/aminry/decisio/commit/f1823dd31cb0ceb82f6812e6a47ebc25be6ba47b))

## [0.45.0](https://github.com/aminry/decisio/compare/v0.44.0...v0.45.0) (2026-11-07)


### Features

* **serve:** batch-invariant mode off by default again for the Gemma 4 12B ([#429](https://github.com/aminry/decisio/issues/429)) ([ac40cad](https://github.com/aminry/decisio/commit/ac40cad19c216501031a363d4edc6819149744a1))

## [0.44.0](https://github.com/aminry/decisio/compare/v0.43.0...v0.44.0) (2026-11-06)


### Features

* **image:** a fast-table image variant with the static students built in ([#426](https://github.com/aminry/decisio/issues/426)) ([154e43e](https://github.com/aminry/decisio/commit/154e43e0e9e5ed412a9541d749d8c975fb8e7b17))

## [0.43.0](https://github.com/aminry/decisio/compare/v0.42.0...v0.43.0) (2026-11-06)


### Features

* **serve:** a layout per request ([#423](https://github.com/aminry/decisio/issues/423)) ([af64f53](https://github.com/aminry/decisio/commit/af64f5396467ba3a6d034c741e0ba7904bfb3d65))

## [0.42.0](https://github.com/aminry/decisio/compare/v0.41.0...v0.42.0) (2026-11-05)


### Features

* **bench:** table_latency --kinds, one table arm per student kind ([#419](https://github.com/aminry/decisio/issues/419)) ([03d6c79](https://github.com/aminry/decisio/commit/03d6c79d2be1d5bf3b9b406ac44a19bff87e0f36))
* **serve:** a fast table that learns from traffic learns across the replicas of a shared task store ([#421](https://github.com/aminry/decisio/issues/421)) ([23cf8e3](https://github.com/aminry/decisio/commit/23cf8e39596a06f1370d5b53524273f56b6f8038))
* **serve:** the fast table learns from traffic ([#417](https://github.com/aminry/decisio/issues/417)) ([c008f84](https://github.com/aminry/decisio/commit/c008f84d9d14e677aa1f3f8173f4334aff258938))

## [0.41.0](https://github.com/aminry/decisio/compare/v0.40.1...v0.41.0) (2026-11-05)


### Features

* **serve:** fast-table student kinds: static (the default), encoder and auto ([#414](https://github.com/aminry/decisio/issues/414)) ([3d2847d](https://github.com/aminry/decisio/commit/3d2847d06da0353146fd3f3e5552b2f6fa048119))

## [0.40.1](https://github.com/aminry/decisio/compare/v0.40.0...v0.40.1) (2026-11-05)


### Bug Fixes

* **serve:** the engine's fair lock hands over to one waiter instead of waking all ([#412](https://github.com/aminry/decisio/issues/412)) ([b13cbdf](https://github.com/aminry/decisio/commit/b13cbdf3c4c28bda941305626caf324ef3043f79))

## [0.40.0](https://github.com/aminry/decisio/compare/v0.39.2...v0.40.0) (2026-11-05)


### Features

* **bench:** the fast table's end-to-end latency, table on and off ([408523f](https://github.com/aminry/decisio/commit/408523f4ddde89229a6e6462534a5cf4bf8886a4))


### Performance Improvements

* **serve:** the fast table's encoder runs as a pool of two sessions ([0b4c843](https://github.com/aminry/decisio/commit/0b4c843fd59a285017520363bfc0e23db620a7ec))

## [0.39.2](https://github.com/aminry/decisio/compare/v0.39.1...v0.39.2) (2026-11-04)


### Bug Fixes

* **serve:** x-decisio-server-ms covers the whole request, certified task reads included ([#405](https://github.com/aminry/decisio/issues/405)) ([88a6baf](https://github.com/aminry/decisio/commit/88a6baf9a00ffc315eab149b80aa44df96ef2fbe))

## [0.39.1](https://github.com/aminry/decisio/compare/v0.39.0...v0.39.1) (2026-11-04)


### Bug Fixes

* **serve:** a choice over 255 options keeps System One's exact 422 message ([#400](https://github.com/aminry/decisio/issues/400)) ([88d080e](https://github.com/aminry/decisio/commit/88d080e38e542478fa69f5a671fca03e506f3897))

## [0.39.0](https://github.com/aminry/decisio/compare/v0.38.0...v0.39.0) (2026-11-04)


### Features

* **serve:** batch-invariant kernels on by default for the Gemma 4 12B (bf16, FP8, adapters) ([#385](https://github.com/aminry/decisio/issues/385)) ([2c960e3](https://github.com/aminry/decisio/commit/2c960e31fadb6277a1500b0c11edd67f7ce0e55f))


### Bug Fixes

* **serve:** no state-boundary warm-up when vLLM's prefix cache is off ([#395](https://github.com/aminry/decisio/issues/395)) ([5e1103c](https://github.com/aminry/decisio/commit/5e1103c656b5a8f45987626592c2239da3e2a7e4))

## [0.38.0](https://github.com/aminry/decisio/compare/v0.37.0...v0.38.0) (2026-10-31)


### Features

* **serve:** --deterministic-compile, an opt-in compile with no timed choices ([#350](https://github.com/aminry/decisio/issues/350)) ([5d8d8bf](https://github.com/aminry/decisio/commit/5d8d8bf16aa5c9fb97bc3aa155a61f036cbc41ef))
* **serve:** the fast table's encoder runs through ONNX Runtime ([#383](https://github.com/aminry/decisio/issues/383)) ([563c5bd](https://github.com/aminry/decisio/commit/563c5bd44ff68b89a0c5b5b19b3cdce371327846))

## [0.37.0](https://github.com/aminry/decisio/compare/v0.36.0...v0.37.0) (2026-10-31)


### Features

* **serve:** an opt-in fast table for fixed-option tasks ([757cebf](https://github.com/aminry/decisio/commit/757cebf07766c35af6b139ebc66cedd4348017ed))
* **serve:** teach a task whose options change with every request (options: dynamic) ([#377](https://github.com/aminry/decisio/issues/377)) ([78b76ae](https://github.com/aminry/decisio/commit/78b76ae73b14610056df3f18d8d3ba24323dca84))


### Bug Fixes

* **readout:** a state that quotes a thinking tag is not refused as an open thinking block ([#376](https://github.com/aminry/decisio/issues/376)) ([3ae34b1](https://github.com/aminry/decisio/commit/3ae34b11e99c949fef222489c8b615ffed984aa4))

## [0.36.0](https://github.com/aminry/decisio/compare/v0.35.0...v0.36.0) (2026-10-30)


### Features

* **readout:** the intent head needs 2 labelled examples of every option, not 5 ([#371](https://github.com/aminry/decisio/issues/371)) ([46e7adf](https://github.com/aminry/decisio/commit/46e7adfa3f6d52aeed204440ca75c4706c744351))

## [0.35.0](https://github.com/aminry/decisio/compare/v0.34.0...v0.35.0) (2026-10-26)


### Features

* **serve:** think on chosen question types, a repository's long-state ceiling, the commit-think flavor ([#353](https://github.com/aminry/decisio/issues/353)) ([4d3c81a](https://github.com/aminry/decisio/commit/4d3c81af2b0ab986f93cd9d0b90c1830a087a5d4))

## [0.34.0](https://github.com/aminry/decisio/compare/v0.33.0...v0.34.0) (2026-10-26)


### Features

* **hub:** a tuned model can be an MLX repository ([#352](https://github.com/aminry/decisio/issues/352)) ([f1a0c24](https://github.com/aminry/decisio/commit/f1a0c2420733f34e44941a29afa3f394f238daf8))

## [0.33.0](https://github.com/aminry/decisio/compare/v0.32.0...v0.33.0) (2026-10-25)


### Features

* **hub-fp8:** --gptq, error-compensating FP8 rounding in the merge ([#346](https://github.com/aminry/decisio/issues/346)) ([e24efb8](https://github.com/aminry/decisio/commit/e24efb875a204e48d29db00a24e4a8406f2d6360))
* **serve:** --emulate-precision-casts, on by default for FP8 bases ([#349](https://github.com/aminry/decisio/issues/349)) ([abe00c6](https://github.com/aminry/decisio/commit/abe00c6ffab42f10038349aef3480b4a355a033a))

## [0.32.0](https://github.com/aminry/decisio/compare/v0.31.0...v0.32.0) (2026-10-25)


### Features

* **hub:** hub_fp8 convert and merge can leave projections in bf16 (--keep-bf16) ([#340](https://github.com/aminry/decisio/issues/340)) ([5baf1ae](https://github.com/aminry/decisio/commit/5baf1aec7d6140e9ff774c904d6d6afe9ff2361e))
* **hub:** hub_fp8 convert|merge and hub_bf16 merge write into a folder of their own ([#343](https://github.com/aminry/decisio/issues/343)) ([23ef954](https://github.com/aminry/decisio/commit/23ef954429473b890927a2fda9b86c26fbfefb67))
* **hub:** tuned-config --external-form records a tuned FP8 checkpoint made by another tool ([#344](https://github.com/aminry/decisio/issues/344)) ([f3551dc](https://github.com/aminry/decisio/commit/f3551dc7337b98fbafbd6369b8d3ecddc6d00ba4))
* **serve:** --batch-invariant, and a tuned repository can make vLLM's batch-invariant kernels its default ([#341](https://github.com/aminry/decisio/issues/341)) ([cba2245](https://github.com/aminry/decisio/commit/cba2245cefbe9e11fec2e8a9a8dfaaa42a2ff576))

## [0.31.0](https://github.com/aminry/decisio/compare/v0.30.0...v0.31.0) (2026-10-25)


### Features

* **hub:** a tuned repository can be a flavor of the model ([#335](https://github.com/aminry/decisio/issues/335)) ([19fb70a](https://github.com/aminry/decisio/commit/19fb70a08f05459ad8db2a8a01a4c7dfab4ecc7f))
* **hub:** the adapter's repository name is optional in a tuned repository's file ([#337](https://github.com/aminry/decisio/issues/337)) ([fc810a3](https://github.com/aminry/decisio/commit/fc810a3f45866665017c1e29df3da5e1a4fea4f2))

## [0.30.0](https://github.com/aminry/decisio/compare/v0.29.0...v0.30.0) (2026-10-25)


### Features

* **serve:** --base gemma-4-31b-bf16, the 31B served in bf16 without quantization ([#333](https://github.com/aminry/decisio/issues/333)) ([0b0326b](https://github.com/aminry/decisio/commit/0b0326be7e6a17a36d7899e51e7103259855d7f6))

## [0.29.0](https://github.com/aminry/decisio/compare/v0.28.1...v0.29.0) (2026-10-25)


### Features

* **serve:** a header that lists as many of the questions as fit the context ([#329](https://github.com/aminry/decisio/issues/329)) ([23b57e4](https://github.com/aminry/decisio/commit/23b57e4132a30b1a3bedabd63bab09b093dd76b2))

## [0.28.1](https://github.com/aminry/decisio/compare/v0.28.0...v0.28.1) (2026-10-25)


### Bug Fixes

* **serve:** the 12B's calibrated yes/no temperature fitted per precision on items that share no text with a public test set, and a warning from the adapter fit tool ([#325](https://github.com/aminry/decisio/issues/325)) ([8efbff2](https://github.com/aminry/decisio/commit/8efbff2538422a511635906a12eb290caa489cc0))

## [0.28.0](https://github.com/aminry/decisio/compare/v0.27.1...v0.28.0) (2026-10-25)


### Features

* **serve:** --default-adapter, a loaded adapter that answers requests naming none ([7f5d58f](https://github.com/aminry/decisio/commit/7f5d58fa0e45afa7e9f8e19d73f350220e0c465d))
* **serve:** the 12B calibrated and commit flavors start, with their calibrated temperatures ([7392595](https://github.com/aminry/decisio/commit/73925950f6d9ae184bd5816db1c432b6a95d6b05))
* **serve:** the commit flavor replaces thinking-commit ([cf8202a](https://github.com/aminry/decisio/commit/cf8202a9a17b2be1239a08ae05a9319e0928e57b))

## [0.27.1](https://github.com/aminry/decisio/compare/v0.27.0...v0.27.1) (2026-10-24)


### Documentation

* say a rented card, not where it was rented ([#310](https://github.com/aminry/decisio/issues/310)) ([f8868ef](https://github.com/aminry/decisio/commit/f8868ef31bd7ae4d64fadb3075cd0cdf574c9e2d))

## [0.27.0](https://github.com/aminry/decisio/compare/v0.26.0...v0.27.0) (2026-10-24)


### Features

* **serve:** --flavor, named configurations of the same weights (calibrated, thinking-commit, read-enhanced) ([22081c0](https://github.com/aminry/decisio/commit/22081c0a2d532cc9cd9296a3aaa7047126043ca7))
* **serve:** --read-twice-under N, an opt-in for Decision Index runs (never the default) ([#296](https://github.com/aminry/decisio/issues/296)) ([f7f9bd4](https://github.com/aminry/decisio/commit/f7f9bd4a499a6e4d04014ae9e61e03a821c43cc4))
* **serve:** a base's profile can carry per-type temperatures (yes/no, score) and choice bands ([f399c51](https://github.com/aminry/decisio/commit/f399c51f0bedf223f034d36927dc6dbcd0c0d0bb))
* **serve:** think-mode temperatures per question type (defaults.think_temperatures, --think-temperature, fit-think) ([#278](https://github.com/aminry/decisio/issues/278)) ([60516b4](https://github.com/aminry/decisio/commit/60516b4de0db2df90fa79499e4675bb38dd01f20))


### Bug Fixes

* **serve:** truncate counts the header's question list in the room it leaves for the state ([#305](https://github.com/aminry/decisio/issues/305)) ([46f7c60](https://github.com/aminry/decisio/commit/46f7c6013aeda01b1ebb4a35701d3f5134929075))

## [0.26.0](https://github.com/aminry/decisio/compare/v0.25.0...v0.26.0) (2026-10-23)


### ⚠ BREAKING CHANGES

* **serve:** the 31B, the 12B and the 12B in FP8 now list the request's questions before the state, so their answers change (measured on the 31B: +5.0 points on a Decision Index sample, +4.4 on H776, +7.4 on hard390, -0.4 on dev500). A server that loads tasks, abstention tasks, or an adapter or tuned repository fitted or trained on the plain layout keeps serving plain and says so; --layout plain restores the old behaviour everywhere. Clients that ask a series of different questions about one state want --layout plain: under the header a cached state is not reused for another set of questions.

### Features

* **serve:** an opt-in header prompt layout (--layout header) and --temperatures-file for the base ([#290](https://github.com/aminry/decisio/issues/290)) ([c0b1c08](https://github.com/aminry/decisio/commit/c0b1c08dbeddf0e58fc2450012245ab9ba2d7b71))
* **serve:** the Gemma bases are served with the header layout; held at plain where tasks or adapters need it ([#293](https://github.com/aminry/decisio/issues/293)) ([fdffb65](https://github.com/aminry/decisio/commit/fdffb65ffd1251455b84e8d79f2f530630d889fe))

## [0.25.0](https://github.com/aminry/decisio/compare/v0.24.0...v0.25.0) (2026-10-22)


### Features

* **serve:** a shared task store for replicas (--task-store), on object storage ([#287](https://github.com/aminry/decisio/issues/287)) ([931367f](https://github.com/aminry/decisio/commit/931367f39a2d63ab6ebf058790111740dc48c177))
* **serve:** taught tasks saved to disk (--tasks-dir), abstention tasks importable and removable, --require-tasks ([#284](https://github.com/aminry/decisio/issues/284)) ([8fae197](https://github.com/aminry/decisio/commit/8fae197aee713f74da56d365f74cce03040ef497))

## [0.24.0](https://github.com/aminry/decisio/compare/v0.23.0...v0.24.0) (2026-10-22)


### Features

* **serve:** the Gemma 4 12B in FP8 beside bf16 (gemma-4-12b-fp8) ([#269](https://github.com/aminry/decisio/issues/269)) ([c935b72](https://github.com/aminry/decisio/commit/c935b72751d900410c46b9de9425d7fa523d03ff))


### Bug Fixes

* **deps:** vite 8.3.5 in the pong demo, and Dependabot for its npm lockfile ([#271](https://github.com/aminry/decisio/issues/271)) ([3835323](https://github.com/aminry/decisio/commit/3835323cf51d5d9e0de9832d60167c2a08843a02))
* **serve:** batched mode stalled because vLLM's tokenizer pool deep-copied the tokenizer; the engine's tokenizer, one call at a time ([#280](https://github.com/aminry/decisio/issues/280)) ([2a0bc95](https://github.com/aminry/decisio/commit/2a0bc95f1f195e8b0181b6bde867520af4cfbc62))
* **serve:** thinking wrote reserved readout token ids instead of reasoning on the default engine ([#279](https://github.com/aminry/decisio/issues/279)) ([787acc1](https://github.com/aminry/decisio/commit/787acc1e9af5da027e733a7737d8f2d703a29a86))

## [0.23.0](https://github.com/aminry/decisio/compare/v0.22.0...v0.23.0) (2026-10-21)


### Features

* **serve:** --concurrency batched, the requests waiting for the engine scored together ([#270](https://github.com/aminry/decisio/issues/270)) ([8eb8392](https://github.com/aminry/decisio/commit/8eb839223c8d2312ca23ee383a91b348b66411e2))

## [0.22.0](https://github.com/aminry/decisio/compare/v0.21.2...v0.22.0) (2026-10-20)


### Features

* **hub:** a tuned 12B repository - the adapter merged in fp32 and rounded once to bf16, stochastically ([#254](https://github.com/aminry/decisio/issues/254)) ([0d10978](https://github.com/aminry/decisio/commit/0d109789f62ae5a085b682afed46d6fb772ce2ba))

## [0.21.2](https://github.com/aminry/decisio/compare/v0.21.1...v0.21.2) (2026-10-20)


### Bug Fixes

* **ci:** scan the image for its SBOM with TMPDIR on the root volume, not the 8 GB /tmp tmpfs ([#258](https://github.com/aminry/decisio/issues/258)) ([2c30460](https://github.com/aminry/decisio/commit/2c30460bef49cc56ea3db9c79832798feed2cef8))

## [0.21.1](https://github.com/aminry/decisio/compare/v0.21.0...v0.21.1) (2026-10-20)


### Bug Fixes

* **ci:** free disk space before the image is scanned for its SBOM ([#252](https://github.com/aminry/decisio/issues/252)) ([e465c8a](https://github.com/aminry/decisio/commit/e465c8a846c799daaf0f84b31cf786e05848fbd1))

## [0.21.0](https://github.com/aminry/decisio/compare/v0.20.0...v0.21.0) (2026-10-20)


### Features

* **serve:** think when unsure - an unsure question is read again after the served model has written its reasoning (off by default; --think, a request field, or a tuned repository default) ([35a03a8](https://github.com/aminry/decisio/commit/35a03a8faedf36e70591e3b76be6ff4ea5464dfe))

## [0.20.0](https://github.com/aminry/decisio/compare/v0.19.0...v0.20.0) (2026-10-20)


### Features

* **hub:** decision_config /2 for a tuned model's repository (tuned and defaults sections, tuned-config and check commands) ([0f0c092](https://github.com/aminry/decisio/commit/0f0c092595cbea702e47fa9d46988d9bee29e983))
* **hub:** hub_fp8 merge - a LoRA adapter merged into the base in fp32 and quantized once to FP8 ([3ca0e5e](https://github.com/aminry/decisio/commit/3ca0e5e84a055168c960ce9c368236a946c969ea))
* **serve:** --over-limit truncate - answer a state over the prompt ceiling from its start (never certified, reported in the response) ([ad16bbd](https://github.com/aminry/decisio/commit/ad16bbd4b43fc79c32c7681c8a144a602e699d1c))
* **serve:** a tuned repository's defaults are served - temperatures, choice bands and the commit setting, with the flags above them ([62b3d13](https://github.com/aminry/decisio/commit/62b3d13d6ba10ea126dd3c8eef9a493cafd2273d))
* **serve:** a tuned repository's defaults are served ([#244](https://github.com/aminry/decisio/issues/244)) ([62b3d13](https://github.com/aminry/decisio/commit/62b3d13d6ba10ea126dd3c8eef9a493cafd2273d))

## [0.19.0](https://github.com/aminry/decisio/compare/v0.18.1...v0.19.0) (2026-10-19)


### ⚠ BREAKING CHANGES

* **serve:** the earlier spellings of the debug and route request headers are no longer read; send x-decisio-debug and x-decisio-route

### Features

* **serve:** the earlier spellings of the debug and route request headers are no longer read; send x-decisio-debug and x-decisio-route ([2b08ccd](https://github.com/aminry/decisio/commit/2b08ccdcbf917738f56ac4fd57555bc679d6e5ae))

## [0.18.1](https://github.com/aminry/decisio/compare/v0.18.0...v0.18.1) (2026-10-19)


### Bug Fixes

* **serve:** a re-certification derives min_examples from its new alpha and delta unless the original call asked for more than they need ([#233](https://github.com/aminry/decisio/issues/233)) ([cd3f3cd](https://github.com/aminry/decisio/commit/cd3f3cdb6203c99cc16d68af40ae9792ca8f0a66))

## [0.18.0](https://github.com/aminry/decisio/compare/v0.17.0...v0.18.0) (2026-10-19)


### Features

* **serve:** an adapter carries its own temperatures per question type, and its identity and temperatures are in the serving-stack fingerprint ([#207](https://github.com/aminry/decisio/issues/207)) ([72e8aff](https://github.com/aminry/decisio/commit/72e8aff27154c57338ab69e432ed6420a567e6dc))
* **serve:** reference docs generated from the code - an OpenAPI file of the served routes and models and a table of the server's flags, written at release time ([#224](https://github.com/aminry/decisio/issues/224)) ([35d4287](https://github.com/aminry/decisio/commit/35d42879babdf398a9ea2fbc538d93f6004d9115))
* **serve:** the image count of a request is limited by the context, not by a cap of 2 (--max-images, default 128) ([#222](https://github.com/aminry/decisio/issues/222)) ([24568fc](https://github.com/aminry/decisio/commit/24568fc8e4ba428a8a3cde563b55d5a862190771))


### Bug Fixes

* **serve:** --image-model's text and image engines default to shares that fit one card (0.47 and 0.49), and a pair that cannot fit is refused before either engine is built ([#227](https://github.com/aminry/decisio/issues/227)) ([4693205](https://github.com/aminry/decisio/commit/4693205bd6d0bfba2724c288989ff5c4e1396233))
* **serve:** every thread that calls the in-process engine runs on the stream the engine was warmed up on (Marlin W4A16 checkpoints) ([#215](https://github.com/aminry/decisio/issues/215)) ([8454d7d](https://github.com/aminry/decisio/commit/8454d7dc47ff0cd72fb5fe8769eeadfd393f84c6))

## [0.17.0](https://github.com/aminry/decisio/compare/v0.16.0...v0.17.0) (2026-10-18)


### Features

* **serve:** System One's assets - placeholders in the state and the questions are bound to images, in JSON and multipart ([#221](https://github.com/aminry/decisio/issues/221)) ([b6bf2fe](https://github.com/aminry/decisio/commit/b6bf2fe8526c57291a5af2e5631b3a352af5f65e))


### Bug Fixes

* **serve:** a choice with more than 255 options is a 422 like System One's, and conformance gate C5 compares the wire with System One's OpenAPI ([#219](https://github.com/aminry/decisio/issues/219)) ([d95c891](https://github.com/aminry/decisio/commit/d95c8915d3177c8198e8d1bbab0001a317fab3cf))

## [0.16.0](https://github.com/aminry/decisio/compare/v0.15.0...v0.16.0) (2026-10-18)


### Features

* **serve:** a certified task's questions are scored by the function that certified them, and registration records how far the served confidences are ([#211](https://github.com/aminry/decisio/issues/211)) ([a494297](https://github.com/aminry/decisio/commit/a4942971ae605fd55609b19e591b387bef13b24e))
* **serve:** a confidence signal in the traffic monitor, certification that stops while it alerts, and a warning for a task with no catch-all option ([#214](https://github.com/aminry/decisio/issues/214)) ([f7ba1ed](https://github.com/aminry/decisio/commit/f7ba1edd950964a80c85d3afc746b1182f20689c))


### Bug Fixes

* **serve:** refuse a checkpoint of a model type no base serves instead of giving it the Qwen profile ([#213](https://github.com/aminry/decisio/issues/213)) ([a1bc43c](https://github.com/aminry/decisio/commit/a1bc43cdc8c21deb6f63c6d1bc505cee52b125bc))
* **serve:** the MLX backend downloads --model at --revision, and the revision is in the fingerprint when given ([#210](https://github.com/aminry/decisio/issues/210)) ([3fdadd8](https://github.com/aminry/decisio/commit/3fdadd808b991bd9238bb5c761d59cb7405d78b2))

## [0.15.0](https://github.com/aminry/decisio/compare/v0.14.0...v0.15.0) (2026-10-17)


### Features

* **serve:** an adapter in the other tensor-name layout is mapped, not refused, and the check runs before the engine is built ([#198](https://github.com/aminry/decisio/issues/198)) ([530971b](https://github.com/aminry/decisio/commit/530971b41123dc376a3997e535129e25eea171ce))


### Bug Fixes

* **serve:** pin the 0.15.0 Hub revisions ([#204](https://github.com/aminry/decisio/issues/204)) ([02f6229](https://github.com/aminry/decisio/commit/02f6229c34ceb8979e2fb8d0942d2425eea9d6f7))

## [0.14.0](https://github.com/aminry/decisio/compare/v0.13.0...v0.14.0) (2026-10-16)


### ⚠ BREAKING CHANGES

* **serve:** without --max-model-len the Gemma bases serve the largest context that fits the card, up to the base's ceiling ([#196](https://github.com/aminry/decisio/issues/196))

### Features

* **serve:** without --max-model-len the Gemma bases serve the largest context that fits the card, up to the base's ceiling ([#196](https://github.com/aminry/decisio/issues/196)) ([39b5852](https://github.com/aminry/decisio/commit/39b5852b65140f31fd488ad550c57259cc9b2990))


### Bug Fixes

* **serve:** /v1/systemone passes a request's adapter to the engine ([#200](https://github.com/aminry/decisio/issues/200)) ([cf90db5](https://github.com/aminry/decisio/commit/cf90db5ff9839b20aa17c4f89909c2d8af982c1b))
* **serve:** pin the 0.14.0 Hub revisions ([#197](https://github.com/aminry/decisio/issues/197)) ([30f43d3](https://github.com/aminry/decisio/commit/30f43d3a0fc2fdf252d96f4505efc32d262ff709))

## [0.13.0](https://github.com/aminry/decisio/compare/v0.12.0...v0.13.0) (2026-10-15)


### Features

* **serve:** a longer context as an opt-in: --max-model-len up to a ceiling per base (12B 65,536, 31B 98,304), and --kv-cache-dtype fp8 ([#179](https://github.com/aminry/decisio/issues/179)) ([f10a364](https://github.com/aminry/decisio/commit/f10a36483b8b027ea4f0776bf3d9f268a1324405))


### Bug Fixes

* **serve:** pin the 0.13.0 Hub revisions; the 31B's weights.method names what was measured ([#191](https://github.com/aminry/decisio/issues/191)) ([26e4b7e](https://github.com/aminry/decisio/commit/26e4b7ee40f37bede8d91c7dcde56df07acc4314))

## [0.12.0](https://github.com/aminry/decisio/compare/v0.11.1...v0.12.0) (2026-10-15)


### Features

* **reference:** a plain-transformers reference for the model repositories ([#123](https://github.com/aminry/decisio/issues/123)) ([00bc619](https://github.com/aminry/decisio/commit/00bc61991e35384ea9894b8dfccd35f64a07d364))
* **serve:** an abstention task can match by option keys, for items that share their labels and not their texts ([#176](https://github.com/aminry/decisio/issues/176)) ([8bd9d20](https://github.com/aminry/decisio/commit/8bd9d20d872b1172a91be00ae4df7530f7681109))
* **serve:** certified answers and a monitor in /v1/tasks ([#155](https://github.com/aminry/decisio/issues/155)) ([a6dd227](https://github.com/aminry/decisio/commit/a6dd227c4292529855da1b3eb688bd96433cef10))
* **serve:** registration names what it read: inputs_sha256 on the calibration and head records ([#177](https://github.com/aminry/decisio/issues/177)) ([14de77b](https://github.com/aminry/decisio/commit/14de77be4b372498a4866527140299af6f525e53))
* **serve:** the intent head carries a temperature, fitted on its out-of-fold logits ([#171](https://github.com/aminry/decisio/issues/171)) ([0ee2dcc](https://github.com/aminry/decisio/commit/0ee2dcc7c28833860872aad772ac2059fc7d4cc3))
* **serve:** vLLM 0.31.0 ([#137](https://github.com/aminry/decisio/issues/137)) ([3f615a3](https://github.com/aminry/decisio/commit/3f615a30c552cdcdc63e7f4ca78175a36e4e8f7d))
* **serve:** vLLM 0.31.0 ([#144](https://github.com/aminry/decisio/issues/144)) ([8375011](https://github.com/aminry/decisio/commit/83750116c1bd66f29955d7f73184fa8457f44199))


### Bug Fixes

* **serve:** /health state_boundary reports running, so a registration being sent is not read as idle ([#147](https://github.com/aminry/decisio/issues/147)) ([4d3fa3b](https://github.com/aminry/decisio/commit/4d3fa3bd3d370600e61224bd962678c452554af1))
* **serve:** a NaN or infinity in an engine's probabilities is a clear 500 that names the model and engine, not a 400 ([#175](https://github.com/aminry/decisio/issues/175)) ([e2a9f09](https://github.com/aminry/decisio/commit/e2a9f09fb13230c99089f766284c341148777ee0))
* **serve:** engine_kwargs reads the base from the checkpoint when the caller gives no family ([#150](https://github.com/aminry/decisio/issues/150)) ([e1404ae](https://github.com/aminry/decisio/commit/e1404aea5573c5311df01c0cd571ba799e2c533e))
* **serve:** refuse a POST that is not JSON with 415, before any work, on every route ([#157](https://github.com/aminry/decisio/issues/157)) ([aabd8fd](https://github.com/aminry/decisio/commit/aabd8fdd1fbd47a82372c79c99990d94b022ac3d))
* the MLX backend sets its own memory and cache limits ([#158](https://github.com/aminry/decisio/issues/158)) ([d21a31c](https://github.com/aminry/decisio/commit/d21a31c989622c8271d98b30c11665688b822386))


### Reverts

* "feat(serve): vLLM 0.31.0 ([#137](https://github.com/aminry/decisio/issues/137))" ([#143](https://github.com/aminry/decisio/issues/143)) ([82f3853](https://github.com/aminry/decisio/commit/82f3853c6b7f859e7427df1c790876402fb29c16))

## [0.11.1](https://github.com/aminry/decisio/compare/v0.11.0...v0.11.1) (2026-10-10)


### Bug Fixes

* **serve:** a request records how long it waited for the engine, and whether a registration was running ([#135](https://github.com/aminry/decisio/issues/135)) ([76d484c](https://github.com/aminry/decisio/commit/76d484cfec1213065efdfdcd8fdcad171cc712d3))
* **serve:** gemma-4-12b registers a state's boundary before the question, as the 31B does ([#128](https://github.com/aminry/decisio/issues/128)) ([b7af9c6](https://github.com/aminry/decisio/commit/b7af9c684d5caead51d7efe093c4a0df0c5d57f4))

## [0.11.0](https://github.com/aminry/decisio/compare/v0.10.0...v0.11.0) (2026-10-09)


### Features

* **hub:** the model repositories are under tachara-ai (Tachara AI Lab), pinned at their 0.11.0 revisions ([#121](https://github.com/aminry/decisio/issues/121)) ([852cce4](https://github.com/aminry/decisio/commit/852cce401a78aeb547e4016c6129adb86c2c8792))
* **serve:** --backend mlx serves gemma-4-31b from an MLX conversion, documented for states up to 16,383 tokens ([#116](https://github.com/aminry/decisio/issues/116)) ([a801341](https://github.com/aminry/decisio/commit/a801341211649def233529359d21d78c43fbe25f))


### Bug Fixes

* **serve:** --backend mlx refuses any checkpoint whose config.json declares FP8 quantization ([#120](https://github.com/aminry/decisio/issues/120)) ([18229d2](https://github.com/aminry/decisio/commit/18229d25dddf8c19aca6c5c3263bd91fd21947a5))
* **serve:** a prompt over the context is a 422 with a clear detail, not a bare 500 ([#124](https://github.com/aminry/decisio/issues/124)) ([a51be6d](https://github.com/aminry/decisio/commit/a51be6d9e96d84f8cd4dd31b8e3b7fb3a5c01046))

## [0.10.0](https://github.com/aminry/decisio/compare/v0.9.0...v0.10.0) (2026-10-08)


### ⚠ BREAKING CHANGES

* **serve:** a vLLM server started with neither `--base` nor `--model`, and the container, now serve gemma-4-31b (a 96 GB card); set `--base qwen3.6-35b-a3b` or `DECISIO_BASE=qwen3.6-35b-a3b` to keep the previous Qwen behaviour (docs/upgrading.md).

### Features

* **hub:** the 31B's FP8 checkpoint is made on a CPU as vLLM quantizes it on load, and the engine's FP8 weights can be fingerprinted ([#113](https://github.com/aminry/decisio/issues/113)) ([94d675c](https://github.com/aminry/decisio/commit/94d675c779ad14da9770926a2fdec21559e1ba79))
* **serve:** --base takes a decisio model repository; decision_config.json is exported from each base's profile ([#110](https://github.com/aminry/decisio/issues/110)) ([9d352de](https://github.com/aminry/decisio/commit/9d352def278e79e99eacf4eb6fd1c51ddeb3cfba))
* **serve:** the default base is Gemma 4 31B, served from its FP8 repository ([#114](https://github.com/aminry/decisio/issues/114)) ([389fe13](https://github.com/aminry/decisio/commit/389fe13787ca0831a50b43cdf9e24396c44fab22))
* **serve:** the MLX prefix cache budget is the base's: 7,400 MiB for gemma-4-12b, 2,048 MiB for the Qwen base ([#112](https://github.com/aminry/decisio/issues/112)) ([71facc7](https://github.com/aminry/decisio/commit/71facc77a0e645b8023fd0a61554ea9175bbb741))

## [0.9.0](https://github.com/aminry/decisio/compare/v0.8.2...v0.9.0) (2026-10-07)


### Features

* **serve:** register a state's boundary after the response on the Gemma bases, so a first question does not wait for it ([#99](https://github.com/aminry/decisio/issues/99)) ([787df0e](https://github.com/aminry/decisio/commit/787df0e6d097e4ea3106f3e2b459661f4f8d81aa))

## [0.8.2](https://github.com/aminry/decisio/compare/v0.8.1...v0.8.2) (2026-10-07)


### Bug Fixes

* **serve:** --backend mlx refuses gemma-4-31b by the resolved base, so a 31B conversion without --base is refused too ([#100](https://github.com/aminry/decisio/issues/100)) ([f6cc1e8](https://github.com/aminry/decisio/commit/f6cc1e86d221ebc175c719de6d344084ceb9d5db))

## [0.8.1](https://github.com/aminry/decisio/compare/v0.8.0...v0.8.1) (2026-10-05)


### Bug Fixes

* **serve:** a single question registers its state's boundary on the Gemma bases, so the next question reads the state from the cache ([#93](https://github.com/aminry/decisio/issues/93)) ([573d7d6](https://github.com/aminry/decisio/commit/573d7d698c830890f8624b4b69261c31dda278c2))
* **serve:** close the engine-death races; loop those tests under load nightly with the slow tier on a hosted runner ([#91](https://github.com/aminry/decisio/issues/91)) ([3c51e79](https://github.com/aminry/decisio/commit/3c51e795edd650760ba5c49ee65e55b561dec4c7))

## [0.8.0](https://github.com/aminry/decisio/compare/v0.7.2...v0.8.0) (2026-10-05)


### Features

* **serve:** the engine runs in the server's process by default; gemma-4-31b scores several questions warm ([#86](https://github.com/aminry/decisio/issues/86)) ([efd2b83](https://github.com/aminry/decisio/commit/efd2b83943c5dffaf9b692e138f4bffaaa79d1c1))

## [0.7.2](https://github.com/aminry/decisio/compare/v0.7.1...v0.7.2) (2026-10-05)


### Bug Fixes

* **serve:** a dead engine turns /health to 503, is refused fast and ends the server with code 70 ([#78](https://github.com/aminry/decisio/issues/78)) ([8b367d9](https://github.com/aminry/decisio/commit/8b367d92c39244385069571f59f1d2dbb1f51cf9))

## [0.7.1](https://github.com/aminry/decisio/compare/v0.7.0...v0.7.1) (2026-10-05)


### Bug Fixes

* **serve:** --head-engine gives the second engine the server's prompt format and base ([#76](https://github.com/aminry/decisio/issues/76)) ([993db22](https://github.com/aminry/decisio/commit/993db2200153c1db91854f525b96182a0577fbbb))

## [0.7.0](https://github.com/aminry/decisio/compare/v0.6.0...v0.7.0) (2026-10-05)


### Features

* **serve:** --engine-process in|separate, where vLLM's engine runs (default separate) ([#74](https://github.com/aminry/decisio/issues/74)) ([bbff50f](https://github.com/aminry/decisio/commit/bbff50f7c686b7c55ea00817705c5229699b3d9f))

## [0.6.0](https://github.com/aminry/decisio/compare/v0.5.0...v0.6.0) (2026-10-05)


### Features

* **serve:** Gemma 4 31B as a third base (--base gemma-4-31b), FP8 on load ([#71](https://github.com/aminry/decisio/issues/71)) ([73f0eff](https://github.com/aminry/decisio/commit/73f0eff184d44529a47726a4fc2e98045dca849f))

## [0.5.0](https://github.com/aminry/decisio/compare/v0.4.1...v0.5.0) (2026-10-04)


### Features

* the Gemma base on a Mac with --backend mlx, 6-bit by default ([#69](https://github.com/aminry/decisio/issues/69)) ([587c8b2](https://github.com/aminry/decisio/commit/587c8b26a9eb71ddc0080686a512f4bd73738ed8))

## [0.4.1](https://github.com/aminry/decisio/compare/v0.4.0...v0.4.1) (2026-10-04)


### Bug Fixes

* **serve:** load the pinned revision in packed mode, the hf stand-in and the second-engine head ([#65](https://github.com/aminry/decisio/issues/65)) ([b0b4ea5](https://github.com/aminry/decisio/commit/b0b4ea58dd6cbf5275bdcc627ec0c3cb18d7a93e))
* **serve:** pin the Qwen base's checkpoint revision at 95a723d ([#63](https://github.com/aminry/decisio/issues/63)) ([9a36b96](https://github.com/aminry/decisio/commit/9a36b9681d1a1b7b3d83e90286ef9ffcb90fcc9b))

## [0.4.0](https://github.com/aminry/decisio/compare/v0.3.0...v0.4.0) (2026-10-04)


### Features

* **serve:** Gemma 4 12B as a second base (--base gemma-4-12b) ([#48](https://github.com/aminry/decisio/issues/48)) ([61d7519](https://github.com/aminry/decisio/commit/61d7519bfed0910747970c2ff862ca10074a454d))


### Bug Fixes

* **conformance:** C4 applies each question type's served temperature ([#60](https://github.com/aminry/decisio/issues/60)) ([4ab98af](https://github.com/aminry/decisio/commit/4ab98afe0de5ce6ef6203d47bf45d913d0a1abd4))

## [0.3.0](https://github.com/aminry/decisio/compare/v0.2.0...v0.3.0) (2026-10-04)


### ⚠ BREAKING CHANGES

* **serve:** tasks registered under the earlier compact layout are not applied by the new default (the layout enters the task fingerprint and the yes/no rendering a yes/no question's task key); register them again, or serve them with --prompt-tail compact --noul-rendering words. --mode packed reads only the compact layout and needs --prompt-tail compact.

### Features

* **demos:** four demos on a System One server, judged decision by decision, with clips rendered from trajectories ([#33](https://github.com/aminry/decisio/issues/33)) ([86abd52](https://github.com/aminry/decisio/commit/86abd5243fa595a89426e11aa63a60d47cbbc955))
* **serve:** --noul-commit, an opt-in transform reporting yes/no answers inside 0.20 to 0.80 at the band's edge ([#53](https://github.com/aminry/decisio/issues/53)) ([62dfe1f](https://github.com/aminry/decisio/commit/62dfe1fa9af8bb490a53c1a1cccee345adbc2020))
* **serve:** the spaced layout and yes/no as named letters are the served default, with T 1.506 and choice T 1.370 ([6c581d4](https://github.com/aminry/decisio/commit/6c581d46e5062d902763b6aa9adee0600cc022e1))

## [0.2.0](https://github.com/aminry/decisio/compare/v0.1.1...v0.2.0) (2026-10-03)


### ⚠ BREAKING CHANGES

* **serve:** no padding (--pad-policy none) is the MLX backend's default ([#46](https://github.com/aminry/decisio/issues/46))
* --multi-question sequential and --describe-options are the served defaults ([#38](https://github.com/aminry/decisio/issues/38))

### Features

* --describe-options shows an option's description alone when it has one (off by default) ([#36](https://github.com/aminry/decisio/issues/36)) ([f2d936e](https://github.com/aminry/decisio/commit/f2d936e5cbcdcd8f1880f1569121478e37b0c3ba))
* --multi-question sequential and --describe-options are the served defaults ([#38](https://github.com/aminry/decisio/issues/38)) ([06a1273](https://github.com/aminry/decisio/commit/06a1273fcb1668c856fd182008db26b81f90c1d4))
* --multi-question sequential makes each answer equal the question asked alone; stage timings and --pad-policy; README wording for multi-question requests ([#35](https://github.com/aminry/decisio/issues/35)) ([5461e0e](https://github.com/aminry/decisio/commit/5461e0e90e039a24c0426555d8801e003d81bc9c))
* **serve:** --noul-rendering words|letters|letters-keys (words by default) ([#44](https://github.com/aminry/decisio/issues/44)) ([597f383](https://github.com/aminry/decisio/commit/597f3838cdf0e4a7f89b87f2fd5a007f4e850ffe))
* **serve:** --noul-rendering words|letters|letters-keys, how a yes/no question is asked (words by default) ([597f383](https://github.com/aminry/decisio/commit/597f3838cdf0e4a7f89b87f2fd5a007f4e850ffe))
* **serve:** --pad-policy row, a single-question row padded to end on the block boundary (off by default) ([#45](https://github.com/aminry/decisio/issues/45)) ([8ccf143](https://github.com/aminry/decisio/commit/8ccf14367f13ff9ceb09726b2959072351873d03))
* **serve:** a cross-request prefix cache for the MLX engine (--prefix-cache-mb) ([#47](https://github.com/aminry/decisio/issues/47)) ([8e3f54f](https://github.com/aminry/decisio/commit/8e3f54f645faaf16329f7be2b317f1071cc9bf89))
* **serve:** an MLX engine for the text route on Apple silicon (--backend mlx) ([#39](https://github.com/aminry/decisio/issues/39)) ([f3c5026](https://github.com/aminry/decisio/commit/f3c5026dc03da3af71958d187a15e997a30d1d27))
* **serve:** no padding (--pad-policy none) is the MLX backend's default ([#46](https://github.com/aminry/decisio/issues/46)) ([2c1204e](https://github.com/aminry/decisio/commit/2c1204e4a6c0db22f1c95f20d0b5cfe1575b7a5b))


### Bug Fixes

* task registration on a certain readout, and the CPU stand-in's head engine (two HTTP 500s) ([#49](https://github.com/aminry/decisio/issues/49)) ([6e71298](https://github.com/aminry/decisio/commit/6e7129842ef9460ed35897d598e9b86affde6f2a))

## [0.1.1](https://github.com/aminry/decisio/compare/v0.1.0...v0.1.1) (2026-10-01)


### Bug Fixes

* **ci:** attest a CycloneDX SBOM of the image instead of SPDX ([#22](https://github.com/aminry/decisio/issues/22)) ([eef30b4](https://github.com/aminry/decisio/commit/eef30b4a8a99d82a3b1b14303ff1f9586a2b7a7e))

## [0.1.0](https://github.com/aminry/decisio/compare/v0.1.0...v0.1.0) (2026-10-01)


### Features

* a generator for the conformance items file from two public sets ([#18](https://github.com/aminry/decisio/issues/18)) ([77f1bbd](https://github.com/aminry/decisio/commit/77f1bbde3c23cf81d77bd38229df0a028a5efe71))


### Bug Fixes

* the head's output-layer rows load from a Hugging Face repo id as well as a local directory ([9d7d0ab](https://github.com/aminry/decisio/commit/9d7d0ab8133e682a336de8600a7588173c9a94dd))


### Documentation

* community files, CI and release tooling ([#2](https://github.com/aminry/decisio/issues/2)) ([4dc5388](https://github.com/aminry/decisio/commit/4dc5388eb5743f1ddc19845723d22ca0499e8fdb))
* launch checklist for the public flip ([#4](https://github.com/aminry/decisio/issues/4)) ([c79ec96](https://github.com/aminry/decisio/commit/c79ec9675bc2415a0ae5f045c2051a55022b2849))
* launch checklist gate for the image's first GPU start; README says it is pending ([dff92fb](https://github.com/aminry/decisio/commit/dff92fbe407336858ea26216a81c6ba0587aab96))
* launch checklist records the flip and corrects three steps ([#14](https://github.com/aminry/decisio/issues/14)) ([93a885d](https://github.com/aminry/decisio/commit/93a885dc82441aa77df39df304e0421d2e7ad7ac))
* launch checklist section for the maintainer's commit signing ([80e36ca](https://github.com/aminry/decisio/commit/80e36caa08c013d0a2fa11618baedc30695d5e35))
* README section Run with Docker; launch checklist covers the image ([2e93c65](https://github.com/aminry/decisio/commit/2e93c65f57cb4fc2f77b714666b593763b848616))
* record that the merge settings of checklist 2.1 are applied ([7b60810](https://github.com/aminry/decisio/commit/7b608109eed12618de516bfef6f56928c00fc4b5))
* record the history rebuild of main in the launch checklist ([b5688cc](https://github.com/aminry/decisio/commit/b5688cc3da89bc181855d1da2b6b10e5ece14ab8))
