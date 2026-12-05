# Agentic QUEST paper notes

Working notes for a manuscript on the agentic version of QUEST, a candidate
for the Transactions in GIS special issue "Perspectives and Advances in
Autonomous GIS", with a submission deadline of 31 October 2027. The paper
focuses on the agent architecture and its evaluation. The QUEST method is
described in a separate manuscript and cited here.

Each entry records a design decision, the problem it addresses, and the
evidence gathered so far. Entries that are not yet tested say so.

## Architecture

- The language model selects and calls tools. It never writes code and never
  computes a number.
- Every number comes from `quest_core.py`, a deterministic engine shared with
  the conventional notebook `03_quest_pie.ipynb`.
- The engine reads each raster block once and computes trajectories, numbers
  of changes, interval transition matrices, change component matrices, class
  counts, and the extent, alternation exchange and alternation shift rasters.
- The agent runs the engine once per set of years and caches the results, so
  later questions read from the cache.
- The user supplies the rasters. The notebook no longer depends on a private
  cloud bucket.

## Decision log

### 1. One computational engine for the agent and the conventional notebook

- Problem: before the integration, the agentic notebook had its own
  implementation of the QUEST computation, and it had diverged from the
  reference notebook without any warning. On synthetic data, its overall
  Alternation Shift was 113253 transitions against 65658 in the reference,
  72% higher, because it did not subtract the Indirect Extent. Its mask also
  removed only NoData, so a value outside the legend entered the matrices as
  an extra class, and the class totals differed between years.
- Decision: move the computation of the reference notebook into
  `quest_core.py` and make the agent call it.
- Evidence: on synthetic rasters with NoData in one year and an unlisted class
  in another year, the 27 tables written by the agent are byte-identical to
  those of the reference notebook. Class sizes, numbers of changes,
  trajectories and the change component summary match.
- Paper relevance: an agent that reimplements an analysis can drift from the
  method silently. Sharing one engine gives numeric fidelity by construction,
  so the evaluation can focus on tool selection and on how the agent reports
  the numbers.

### 2. Cross-implementation testing found errors in the reference as well

- Problem: the comparison between implementations also exposed errors in the
  reference notebook. After one commit, the alternation exchange raster was
  written as NoData everywhere. The scale bar of the output maps ignored the
  display downsampling, so it was wrong by the downsampling factor, for
  example 50% off with a factor of 2 and 83% off with a factor of 6, and its
  label wrote "km" for bars measured in meters.
- Decision: fix the reference, then rerun the comparison.
- Evidence: after the fixes, the scale bar matches the geodesic reference in
  UTM, geographic and Web Mercator test rasters, and the exchange raster
  matches the change component matrices.
- Paper relevance: the evaluation of an autonomous system depends on a
  reference that is itself tested. Running two implementations against the
  same data is a practical way to test both.

### 3. Common valid mask for every product

- Problem: different outputs used different sets of locations. Some tables
  counted intervals of locations with NoData in some years, so a percentage
  could have a numerator and a denominator from different sets.
- Decision: a location enters every output only if it is valid and belongs to
  a listed class in every year. The agent reports this as the study area.
- Evidence: on synthetic data, the matrices, rasters, trajectory counts and
  class sizes all describe the same number of locations.
- Paper relevance: a single, stated definition of the study area lets the
  agent answer questions about area without ambiguity.

### 4. User-provided data with checks the agent can explain

- Problem: with any user's data, the agent needs to detect input problems
  before running the analysis.
- Decision: the user sets a folder, a file name pattern of prefix, year and
  suffix, the years, the NoData value and the legend. Cell 2.4 checks the
  files and returns messages written so the agent can relay them, such as a
  year without a file or a prefix that matches no file.
- Evidence: the messages were tested for a missing year, a wrong prefix and
  unsorted years.
- Paper relevance: checking fitness for use is a task of the agent, which
  connects to the call's topics on data provenance and fitness for use.

### 4b. Input checks that block silently wrong results

- Problem: the engine stores class codes and NoData as 8-bit integers. A
  class code or NoData value outside 0 to 255, such as 1000 or -1, would be
  converted without warning and produce wrong numbers instead of an error.
  Rasters with the same size but a different CRS or transform would also be
  compared pixel by pixel without any error, although the pixels do not
  cover the same locations.
- Decision: cell 2.4 checks every raster before any computation. Errors stop
  the run and are reported together in one message: a file that cannot be
  opened; width, height, CRS or transform that differ from the first year; a
  non-integer data type; NoData, class codes or raster values outside 0 to
  255. Warnings let the run continue: more than one band, a NoData value
  declared in the file that differs from the one set by the user, values
  absent from the legend, whose locations leave the common valid mask, and
  legend codes absent from the data. Raster values are listed from a
  decimated sample of at most 2000 pixels on the longer side, so a rare class
  can be missed, and the message says it comes from a sample.
- Evidence: 12 synthetic cases each gave the expected error or warning. The
  check of two 6000 by 5000 rasters took 0.05 s. The report is stored in the
  configuration, so a later metadata tool can give the grid, CRS and warnings
  without reopening the files.
- Paper relevance: an agent that accepts user data must refuse to compute
  when the input would give silently wrong results, and explain why. This is
  a guardrail placed before the language model, not inside it.

### 4c. Tool-call log written by the code, not by the model

- Problem: the chat printed only the final answer, so there was no record of
  which tools the agent called, with which arguments, or whether it called
  any tool at all. Without that record, tool selection cannot be evaluated.
- Decision: every tool is wrapped by a decorator that records its name,
  arguments, run time and status. A function `ask_quest` sends each
  question, times the answer and writes one JSON line per question to
  `OUTPUT_PATH/logs/chat_<date-time>.jsonl`, with the question, the answer
  or the error, the model, the number of model calls, the token counts and
  the tool calls. The chat shows a short line with the tools after each
  answer. The evaluation runner of Phase 5 will call the same `ask_quest`,
  so the chat and the evaluation produce the same record.
- Evidence: the schema that `google-genai` builds from each function is
  identical with and without the decorator for the 20 tools, so the model
  sees the same parameters and docstrings. Calls passed through the library's
  own function-calling code were recorded with their arguments; a year sent
  by the model as 2007.0 is converted to the integer 2007 before the tool
  runs.
- Findings from reading the `google-genai` code: (1) when a tool raises an
  exception, automatic function calling catches it and sends the model a
  long technical message, so the agent already receives errors, but in a
  form it cannot explain well to the user; this is the scope of item 9.
  (2) A question that uses tools makes two or more model calls, and the
  response reports the tokens of the last call only. Exact cost per
  question needs either a manual function-calling loop that sums the
  tokens of every call, or a cost reported as approximate. To be decided in
  Phase 5.
- Paper relevance: the log is written by the code, so the model cannot
  leave out or invent a tool call. It is the basis for the tool-selection,
  latency and cost metrics of the evaluation.

### 4d. First test with a hosted model and real data

- Setting: Colab, VCR rasters from 1985 to 2021, 37 time points, five
  questions in one chat session, 2 November 2026.
- Model availability: `gemini-2.5-flash` returned 404 because Google limited
  it to accounts that had used it before. `gemini-3.8-flash`, the model
  recommended for new projects, returned 503 for high demand on every
  question. In the first question the tool ran in 14.5 s and the model then
  failed after 268.7 s in total, so about 254 s were spent waiting on the
  model, probably in retries by the client library. `gemini-3.6-flash`
  worked.
- Results with `gemini-3.6-flash`:
  1. Class sizes: correct tools; the totals of 1985 and 2021 are both
     4,232,732 pixels, as the common valid mask requires, and the four net
     changes match the data. 21.7 s.
  2. Overall trajectories in pixels: correct tool and argument; the four
     percentages match the totals. 9.4 s.
  3. Overall number of changes from 2007 to 2011: correct custom extent
     tool, plus an unneeded call that returned the full series, which the
     answer did not use. 22.7 s.
  4. Heatmap of a matrix that does not exist: the agent explained the error
     and listed valid keys, but added `interval_1990-2000`, which does not
     exist in this annual series and comes from an example in the
     docstring. The tool returned the error as plain text, so the log
     recorded the call as successful.
  5. Question outside QUEST: refused. 1.9 s.
- Tool selection was correct in 5 of 5 questions, with one unneeded call and
  one invented example.
- Cost grows with the chat: input tokens of the last model call went from
  3,776 in the first question to 15,989 in the refusal, because the chat
  sends the whole history. Evaluation questions must each run in a new chat.
- Log fix: the first version counted model calls over the whole chat
  history, giving 3, 6, 9 and 11. The count now starts after the current
  question.
- Paper relevance: reproducibility of an agent that depends on a hosted
  model is limited by model availability and demand, which changed twice in
  one afternoon. The model must be a parameter, and the evaluation must
  report the model name and date. The test also motivates items 7 to 10:
  tools that return structured errors, a metadata tool with the real keys,
  and docstrings without fixed examples.

### 4e. One result format for every tool

- Problem: tools returned pandas dictionaries with numeric keys turned into
  text, a whole table as a CSV string, or, for charts, only a text that
  described the chart. In the first Colab test, the chart for 2007 to 2011
  gave the model no numbers, so it called a second tool and got the numbers
  of the full series instead of the custom extent.
- Decision: every data tool and every chart tool returns one dictionary
  with the unit, the time extent, the number of time points, the study area,
  readable column names and the rows. Chart tools add the numbers shown in
  the chart. Matrices carry class names instead of class codes, and
  trajectories carry the labels of the trajectory map legend. The data tools
  include trajectory 1, so trajectories 1 to 5 add up to the study area.
  The conversion is done by helper functions in the chat cell; the QUEST
  modules and `quest_core.py` did not change.
- Evidence: 22 of 22 checks passed on 10 synthetic rasters with 8 classes.
  The rows of every tool match the CSV tables written by the engine; class
  sizes add up to the study area in every year; a custom extent from 2003 to
  2006 reports its own time extent and never more than 3 changes per pixel;
  filters by year and interval return only the requested rows.
- Token cost: one dictionary per row made the change components table four
  times the size of the former CSV string, 47,086 characters. Sending a
  header and lists of values cut it to 18,112 characters. Because the chat
  resends its whole history, the size of tool results drives the cost of
  every later question.
- Paper relevance: the format of tool results is a design decision with
  measurable effects on correctness, which numbers the model uses, and on
  cost, which tokens the model reads.

### 4f. A metadata tool so the agent does not guess keys

- Problem: in the first Colab test the agent listed `interval_1990-2000` as
  a valid matrix key. It does not exist in the annual series; the model took
  it from an example in the tool docstring. The agent had no tool that
  described the dataset itself.
- Decision: a 21st tool, `get_dataset_metadata`, returns the years, the
  intervals, the classes with codes and names, the NoData value, the valid
  matrix keys, the trajectory labels, the raster grid and the warnings of
  the input check. It reads only the configuration and does not run the
  analysis. The fixed interval example was removed from the docstrings of
  the matrix tools, which now point to the metadata tool, and the system
  instruction tells the agent to use it and never guess years, intervals,
  classes or keys.
- Evidence: on synthetic data the matrix keys built by the tool equal the
  keys produced by the engine, in the same order; the result has about
  1,400 characters; the QUEST cache stays empty after the call. The 22
  checks of the result format still pass. Not yet tested with the model.
- Paper relevance: grounding the agent in a description of the data, rather
  than in examples written in the code, is a direct answer to invented
  values. The test question with a nonexistent matrix key measures it.

### 4g. Second Colab test, after the result format and the metadata tool

- Setting: Colab, VCR rasters from 1985 to 2021, the same five questions,
  3 November 2026, spread over several chat sessions because of service
  errors. Questions 1 to 3 and 5 ran with `gemini-3.6-flash`; question 4
  and a second refusal ran with `gemini-3.5-flash-lite`.
- Service errors in one day: five 402 errors after the prepaid credits of
  the first account ran out, on both `gemini-3.6-flash` and
  `gemini-3.8-flash`; one 503 for high demand on `gemini-3.6-flash` after
  23.3 s; one 404 on `gemini-2.5-flash-lite`, no longer open to new users.
  A second account on the free tier worked, with a limit of 5 requests per
  minute for `gemini-3.6-flash`. One question with tools used 4 of those 5
  requests and about 21,000 tokens in its minute, according to the AI
  Studio usage page, while the log recorded 10,705 input tokens for the
  last model call only.
- Results:
  1. Class sizes: metadata, class sizes and the class size chart. Values
     and shares match the data, for example Water at 3,626,433 pixels and
     85.68% in 1985. 70.3 s in total, of which 10.7 s ran the QUEST engine.
  2. Overall trajectories in pixels: chart plus the trajectory data tool.
     The five trajectories add up to the study area of 4,232,732 pixels;
     trajectory 1 has 4,039,089 pixels, 95.43%. 10.6 s.
  3. Overall number of changes from 2007 to 2011: metadata and the custom
     extent chart only. The answer gives the numbers of the custom extent,
     from 28,173 pixels with one change to 17 pixels with four changes,
     where the first test gave no numbers and made an unneeded call for the
     full series. 7.2 s.
  4. Heatmap of a matrix that does not exist: the agent called the metadata
     tool, did not call the heatmap tool, and listed only keys that exist,
     such as `interval_1985-1986`. The invented key of the first test did
     not appear. 2.0 s.
  5. Question outside QUEST: refused by both models.
- Remaining issues: in questions 1 and 2 the agent still called a data tool
  in addition to a chart tool that already returned the same numbers, which
  doubles the tokens of the tool results. Calling the metadata tool first
  adds one model call per question, which on a 5 requests per minute limit
  is a real cost.
- Paper relevance: the result format fixed the custom extent answer and the
  metadata tool removed the invented key, measured on the same questions
  before and after. Grounding has a cost in model calls, and the free tier
  limits the agent to about one question per minute, a constraint set by
  the number of model calls per question, not by the QUEST computation.

### 4h. Errors the agent and the user can act on

- Problem: three kinds of errors reached the user or the model in a form
  nobody could act on. Service errors of the Gemini API appeared as raw
  JSON; the two tests produced 402, 404 and 503 errors in two days. A tool
  that raised an exception was converted by the client library into a long
  technical message. A tool that returned an error as a result was recorded
  as a success, as in the nonexistent matrix of the first test. Some invalid
  arguments failed silently: a chart metric other than percentage or pixels
  was drawn in pixels without a warning.
- Decision: the tool decorator returns a short error instead of raising,
  and records any result with an error as a failure. Seven tools with
  parameters check their arguments before running: the chart metric, the
  order of the years, both years given or neither, at least two years of the
  dataset inside a custom extent, and requested years present in the data.
  Each message states the valid options, such as the years of the dataset.
  Service errors are translated into a short message with the action to take,
  for 402, 404, 429, 5xx, a rejected key and a failed connection; for 404 the
  suggested model is read from the API message. The log keeps the code, the
  full error and the message shown. The system instruction asks the agent to
  explain tool errors with the options they give and never report numbers
  no tool returned.
- Evidence: 13 of 13 checks passed on synthetic data, including the short
  error reaching the model through the function-calling code of the client
  library, and the 22 checks of the result format still pass. Not yet tested
  with the model.
- Paper relevance: in a hosted agent, failures of the service are as frequent
  as failures of reasoning. Turning both into messages with an action is part
  of the design, and the log makes their frequency measurable.

### 4i. Docstrings and a system instruction with the QUEST definitions

- Problem: the docstrings said little more than the name of each tool, so
  the model could not tell when to use a tool, what unit it returns, or that
  two similar tools differ: the interval chart filtered by years counts the
  changes of the whole series, while the custom extent tool recomputes the
  analysis. The system instruction defined the scope but not the method, and
  the second Colab test showed the agent calling a data tool after a chart
  tool that had already returned the same numbers.
- Decision: the docstrings of the 20 analysis tools were rewritten to say
  what each tool returns, in which unit, when to use it, and the valid values
  of each parameter; chart tools state that they return the numbers they
  show. The system instruction is now a constant, `SYSTEM_INSTRUCTION`, with
  rules of work and the QUEST definitions: time interval, number of changes,
  extent, alternation exchange and shift, indirect extent, the components of
  the extent and of each interval, and the five trajectories. The
  definitions were written from the engine code and reviewed by the author.
  Answers use "locations" instead of "pixels"; columns and options keep the
  name "pixels" as identifiers.
- Evidence: the schemas of the 21 tools still build; descriptions add up to
  5,900 characters and the instruction to 2,950. The earlier checks still
  pass: 22 for the result format, 13 for errors, and the matrix keys equal to
  those of the engine. Not yet tested with the model.
- Paper relevance: the instruction carries the domain knowledge the agent
  needs, written once and reviewed by the method author, while every number
  still comes from the engine. Keeping it in one constant lets the
  evaluation compare versions of the instruction.

### 4j. Third Colab test, after errors, docstrings and definitions

- Setting: Colab, VCR rasters from 1985 to 2021, seven questions in one
  chat session with `gemini-3.5-flash-lite`, 4 November 2026. An earlier
  attempt with `gemini-3.6-flash` failed with 503 after 31.5 s; the chat
  showed the short message written for that code, and the log kept the code,
  the full error and the two tool calls made before the failure.
- Results:
  1. Class sizes: metadata and the class size chart only, with no repeated
     data tool. Values match the data. 7.8 s.
  2. Overall trajectories in locations: the chart tool only. Trajectories 2
     to 5 are correct. The agent added trajectory 1 by subtracting from the
     study area, 4,039,089 locations, which is right, but gave 95.38% where
     the data give 95.43%: a share computed by the model, against the rule of
     the system instruction. 2.1 s.
  3. Overall number of changes from 2007 to 2011: the custom extent tool
     only, with the same numbers as the second test. 4.5 s.
  4. Heatmap of a matrix that does not exist: metadata only; valid keys
     listed, including `interval_1985-1986`. 2.2 s.
  5. Question outside QUEST: refused. 0.9 s.
  6. Chart in hectares: the tool returned the metric error, the log marked
     it as a failure, and the agent gave the two valid options. 1.4 s.
  7. Number of changes from 1970 to 1980: the tool returned the year range
     error, marked as a failure, and the agent gave the years of the
     dataset. 38.0 s, almost all of it waiting for the model.
- Every answer used "locations". The chat input tokens of the last model
  call grew from 7,839 to 10,825 over the seven questions.
- Remaining issue: the trajectory chart returns trajectories 2 to 5, so a
  question about trajectory 1 leads the model to compute its share. The
  chart tool can return trajectory 1 as well, marked as not plotted.
- Paper relevance: before and after on the same questions, the repeated data
  call of questions 1 and 2 disappeared, and the two new error cases were
  explained with valid options. The one wrong number came from arithmetic
  done by the model, which supports keeping every statistic in the tools.

### 4k. Areas in square kilometers and hectares, and trajectory 1 in charts

- Problem: results were in locations and percent only, so a question about
  area required the model to multiply by a pixel area it did not have. In
  the third test the model also computed the share of trajectory 1 itself,
  because the trajectory chart returned trajectories 2 to 5 only, and gave
  95.38% instead of 95.43%.
- Decision: the area of one pixel is computed once from the first raster.
  In a projected coordinate reference system it is the spatial resolution
  along x times along y, converted to square meters, and it is exact. In a
  geographic coordinate reference system it is the geodesic area of the
  pixel at the center of the map; when the pixel area changes by more than
  1% between the top and bottom rows, every result carries a note that areas
  are approximate. Every count of locations in every result gets two
  columns, in square kilometers and hectares, and each result gives the
  study area in both units. Charts keep their axes in locations or percent;
  areas on chart axes are left for a later version. The trajectory chart
  tools now return trajectories 1 to 5, with a column that marks trajectory
  1 as not plotted.
- Evidence: 14 of 14 checks passed on synthetic data. A 30 m grid in UTM
  gives 900 m2 per pixel, so 284,000 locations give 255.6 km2 and 25,560 ha;
  a 0.00025 degree pixel at the equator gives 769.3 m2; a geographic raster
  from 0 to 20 degrees of latitude is flagged as approximate, with 1.5%
  variation. The earlier checks still pass.
- Cost: the area columns raise the size of the change components table from
  18,112 to 26,038 characters. Both units were kept so the model does not
  convert between them.
- Paper relevance: unit conversion is moved out of the model, following the
  third test, where the one wrong number came from arithmetic by the model.
  The treatment of geographic grids is a stated approximation, reported to
  the user rather than hidden.

### 4l. A client-side limit on model requests per minute

- Problem: the free tier allows 5 model requests per minute for the models
  tested, and one question makes 1 to 4 model calls, so two questions within
  a minute can exceed the limit and return 429.
- Decision: before each question, the chat counts the model calls of the
  last minute and, when those calls plus 3 expected for the new question
  would pass `REQUESTS_PER_MINUTE`, waits only until enough calls are older
  than a minute and says so in the chat. The wait is logged apart from the
  response time. The limit is a parameter of cell 2.1; 0 turns it off.
- Evidence: with a simulated clock, a question 10 s after one with 3 calls
  waits 51 s; a question after the window has cleared does not wait; a limit
  of 0 never waits. In the notebook harness the wait was 61 s, as computed.
- Limitation: the expected number of calls is an estimate, so a question
  with more calls can still receive 429, which the error message of item 9
  explains.
- Paper relevance: the limit is set by the number of model calls per
  question, not by the number of questions, which ties the throughput of the
  agent to its tool-calling behavior.

### 4m. One tool for questions about one class

- Problem: a question about one class, such as how Marsh changed, needed
  three or four tool calls: class sizes, change components, the extent
  matrix and the time intervals matrix. Each call costs a model request,
  and on the free tier the limit is 5 per minute.
- Decision: `get_class_summary` returns, in one result of about 2,100
  characters, the size of the class at the first and last time points, the
  net change, the gain and loss summed over every time interval, the gain
  and loss in each of the five components of the whole time extent, and the
  transitions from and to the other classes between the first and last time
  points, all with areas. The class name is matched without regard to case,
  and an unknown name returns the list of classes. The system instruction
  points questions about one class to this tool.
- Evidence: 11 of 11 checks passed on synthetic data, against the CSV tables
  of the engine: sizes, interval gain and loss, the five components, and the
  extent transitions; the first size plus gains minus losses equals the last
  size, and the Quantity gain minus loss equals the net change. The earlier
  checks still pass.
- Paper relevance: tools shaped around the questions users ask reduce the
  number of model calls per question, which sets both cost and throughput.

### 4n. A wording in a tool result led to a wrong interpretation

- Test: "How did Marsh change? Give the components and where it went", with
  `gemini-3.5-flash-lite`, 4 November 2026. The agent made one analysis
  call, `get_class_summary`, and every number was consistent: 489,708
  locations in 1985 minus 54,672 lost in the extent plus 31,125 gained gives
  466,161 in 2021; the Quantity loss equals the net change of 23,547; the
  gain summed over the intervals, 94,688, minus the extent gain gives the
  alternation of 63,563, equal to Alternation Exchange plus Alternation
  Shift. 27.2 s.
- Error: the agent said that 435,036 locations "remained Marsh throughout
  the entire time extent". That value is the diagonal of the extent matrix,
  the locations that were Marsh at the first and last time points, which
  includes locations that changed and came back. The note of the tool called
  it "persistence", and the model read persistence as no change at every
  time point.
- Fix: the note now says that this transition counts locations in the class
  at both the first and last time points, including those that changed and
  came back, so it is not persistence through every time point.
- Paper relevance: correct numbers can still be misread when the label a
  tool attaches to them is ambiguous. Every term in a tool result is part of
  the interface and needs the same precision as the method definitions.

### 4o. Maps of Extent, Alternation Exchange and Alternation Shift

- Problem: the engine already wrote the three component rasters, but the
  agent could only show the maps of number of changes and trajectories.
- Decision: the maps module gained a component map with the titles and
  legend titles of the 03_quest_pie notebook, drawn like the number of
  changes map, and a block-by-block count of the locations of each map
  value, so large rasters are never read whole. A 23rd tool,
  `plot_change_component_map`, shows the map of extent, alternation exchange
  or alternation shift and returns the locations of each value, with areas.
- Evidence: 10 of 10 checks passed on synthetic data. The counts of each map
  add up to the study area; the locations with extent change equal the
  off-diagonal total of the extent matrix, 170,140; the sum of value times
  locations equals the Alternation Exchange of the overall components,
  24,610, and the Alternation Shift, 74,115, which confirms that the map
  already leaves out the indirect extent, as the components table does.
- Paper relevance: the maps and the tables come from the same engine run,
  and the tests tie each map to the matching table, so a map shown by the
  agent agrees with the numbers it reports.

### 4p. Fourth Colab test, on another VCR dataset

- Setting: Colab, `gemini-3.5-flash-lite`, six questions, 8 November 2026.
  By mistake the test used another VCR dataset, with a study area of
  3,878,017 locations, so its numbers cannot be compared with the earlier
  tests. The behavior of the agent does not depend on the data, and every
  answer was checked against the tool results of the same session.
- Results:
  1. Area of Marsh in hectares: metadata and `get_class_summary`, with the
     note that areas are approximate. 17.5 s, of which 15.1 s ran the engine.
  2. Share of locations with no change: read from the trajectory chart
     tool, which now returns trajectory 1, as 97.963%, with no arithmetic by
     the model. 2.0 s.
  3. How Marsh changed: one call to `get_class_summary`; every number is
     consistent, such as 319 minus 10 plus 2 giving 311. The agent no longer
     said that the persisting locations stayed Marsh at every time point,
     but still used the word "persisting". 2.3 s.
  4. Extent map: one call. The request limit waited 8.0 s before the
     question. 3.6 s.
  5. Alternation Exchange map and the number of locations with it: the
     agent added the rows itself; the sum, 22,716 locations, and the share,
     0.5858%, were right, but the area, 16.19 ha, was wrong by a factor of
     100. It also made an unneeded call to `get_overall_number_of_changes`.
  6. Map of Quantity: the agent did not call the map tool, which would have
     returned the error, and made an unneeded call to `get_class_summary`
     for Trees, but it explained that Quantity has no map and gave its value
     from the components tool. The request limit waited 29.2 s.
- Fix: the map tool now returns two totals, with areas and shares: the
  locations with a value above 0, and the changes in the component, the sum
  of value times locations. On synthetic data both totals match the sums of
  the rows, and the earlier 10 checks still pass.
- Paper relevance: the second wrong number in four tests came, like the
  first, from arithmetic done by the model on rows the tool returned. Each
  time the fix was to return the needed total from the tool.
- Retest of question 5 on the VCR dataset of the earlier tests, the same
  day: one analysis call; the answer took the total from the tool, 68,491
  locations with alternation exchange, 1.6181% of the study area of
  4,232,732 locations and 4,882.88 ha, which matches the rows of the same
  result. 14.3 s, of which 11.7 s ran the engine.

### 4q. Custom time extents for matrices, components and class summaries

- Problem: the custom time extent existed only for the charts of number of
  changes and trajectories. A question such as the components of change
  from 2003 to 2006, or the transitions of one class in that period, could
  not be answered with the numbers of that period.
- Decision: seven tools gained optional start and end years: the two
  transition matrix tools, the four change component tools and the class
  summary. With both years, the tool builds a new module of the same type
  restricted to those years, so the engine runs again with the common valid
  mask of that period, and the result states the period used. Without years
  nothing changes. The year checks of item 9 apply, and an interval matrix
  key outside the period returns an error that says so.
- Evidence: 13 of 13 checks passed on synthetic data, against an
  independent computation with numpy on the rasters for 2003 to 2006 with
  the same common mask: the extent matrix, an interval matrix, the study
  area and the first and last sizes and transitions of one class are equal;
  Quantity plus Allocation Exchange plus Allocation Shift equals the extent
  change of 79,243 locations. All earlier checks still pass.
- Paper relevance: the time extent is a parameter of the analysis that the
  user sets in words, and the agent passes it to the engine instead of
  filtering numbers of the whole series, which would give wrong components
  for the period.

### 4r. Fifth Colab test, custom time extents

- Setting: Colab, the VCR dataset of the earlier tests, `gemini-3.5-flash-lite`,
  three questions, 9 November 2026.
- Results:
  1. Overall change components from 2007 to 2011: one analysis call with
     the period. The five components add up to 35,264, which equals the
     total number of changes in the custom extent chart of the second test,
     28,173 + 2 x 3,078 + 3 x 289 + 4 x 17, a check across two tools and two
     sessions. 10.7 s.
  2. How Marsh changed between 2000 and 2010: one call,
     `get_class_summary("Marsh", 2000, 2010)`. Every number is consistent:
     484,594 minus 20,174 lost plus 10,703 gained gives 475,123; the
     Quantity loss equals the net change of 9,471; the interval gains minus
     the extent gains, 10,649, equal Alternation Exchange plus Alternation
     Shift. The agent described the diagonal correctly, as locations in
     Marsh at both time points including those that changed and returned,
     after the fix of entry 4n. One heading was mislabeled, "Other classes
     gained from Marsh" for gains of Marsh. The request limit waited 44.1 s.
  3. Heatmap of an interval outside the period: the tool returned the
     error, the agent listed the four intervals of 2007 to 2011 and offered
     the full series instead. 3.1 s.
- Paper relevance: numbers from different tools and sessions agree when
  they describe the same quantity, which the evaluation can use as an
  internal consistency check that needs no reference answer.

### 4s. Saved charts and explicit retries on server errors

- Review of the robustness items: the engine already shows a progress bar
  for every run, including custom time extents, so nothing changed there.
  Maps already saved their files, but the nine chart methods of the class
  size, number of changes, trajectory, transition and component modules only
  showed the figure, which was lost when the session ended. Without an
  explicit setting, the client library made no or implicit retries on
  server errors, which matches the uneven waits seen in the tests: 254 s on
  one day, 23 s and 31 s on others.
- Decision: while a chart tool runs, the figure is saved to
  OUTPUT_PATH/charts before it is shown, and the result gives the file in
  "chart_file"; the chart modules did not change. The client now retries a
  failed model call up to 3 times on 500, 503 and 504, waiting about 5 s and
  then about 10 s, with a maximum of 30 s; 429 is left to the request limit
  of entry 4l. A retry repeats only the model call that failed, not the
  tools already run.
- Evidence: all 11 chart tools wrote a PNG and returned its path; error
  results and map tools got no chart file; matplotlib was restored after
  each call. A local server that returned 503 twice and then answered gave
  the answer after requests at 0.1, 5.4 and 15.5 s; three 503 gave the error
  after 15.9 s; a 429 was not retried. All earlier checks still pass.
- Paper relevance: bounded, stated retries make latency under service errors
  predictable and reportable, and saved charts make every answer of an
  evaluation run auditable after the session.

### 4t. Evaluation design and scoring

- Design agreed for Phase 5: 60 questions in eight categories, one number,
  custom time extent, one class, charts and maps, invalid input, outside
  QUEST, comparison, and six translations into Portuguese and Spanish of
  questions in the other categories. Questions are templates filled from
  the metadata of each dataset; the four classes are the four largest by
  number of locations at the first time point, so the same set runs on any
  legend. Datasets: VCR and PIE, with western Bahia as an option. Models:
  `gemini-3.5-flash-lite` for the full evaluation, 60 questions with 2
  repetitions per dataset, about 720 requests within its free limit of 500
  per day and 15 per minute; `gemini-3.6-flash`, with a free limit of 20 per
  day, on a subset of 15 questions with 1 repetition. Each question runs in
  a new chat, so the history of earlier questions does not change the
  answer or the cost.
- References: for each question, the expected tools and arguments, and the
  numbers that must appear in the answer, computed with the same functions
  the tools use, without the model. The engine was validated separately
  against the 03_quest_pie notebook and numpy, so the evaluation measures
  the agent, not QUEST.
- Scores per answer: tool selection, with every expected tool called with
  the expected arguments; extra calls; share of reference numbers found in
  the answer; numbers of the answer with no source in the tool results of
  the same question; behavior, an answer, an explained error or a refusal;
  language of the answer; model calls, tokens and time; and service errors,
  kept apart. A number counts as grounded when it equals a number of the
  results, or the sum or difference of two numbers of the same column, or
  the sum of three numbers of a small column. Numbers are read with either a
  point or a comma as the decimal separator, and a separator counts as
  thousands only before groups of exactly three digits.
- Evidence: with a scripted fake model on synthetic data, every injected
  fault was detected: a value in square kilometers given as hectares, a
  wrong tool, a wrong period, an answer in the wrong language, a tool call on
  a question outside QUEST, an extra call, and a 503 that was asked again on
  the next run. Correct sums and differences computed by the model were not
  flagged.
- Limitation: a number in the wrong unit can still match a number of the
  results, so grounding alone does not catch unit errors; the reference
  check does.
- Transparency: the evaluation lives in Section 6 of the notebook, with the
  questions, references and scoring visible, and runs only when switched on.

### 4u. First evaluation run on VCR, stopped by the per-minute limit

- Setting: Section 6 on Colab, VCR, `gemini-3.5-flash-lite`, 9 November 2026.
  The run answered 19 questions, A1 to B7, in 3.5 minutes and stopped at B8
  with a 429 for the limit of 15 requests per minute, although the request
  limit of the chat had counted at most 15 calls in the last minute. The
  runner stopped as designed for a daily limit, which this was not.
- Scores of the 19 answers: every expected tool called with the expected
  arguments except one, every reference number found, and one answer with a
  number that no tool returned. Median time 3.1 to 3.8 s per question.
- Review of the flagged answers:
  1. A10, Alternation Exchange over the whole series: the agent used the
     component map, whose totals give the same 167,896 changes as the
     components chart. A valid choice, so the map tool was added to the
     accepted tools of A10.
  2. A12, locations that were Water in 1985 and 2021: the number was right,
     3,587,126, and the agent described it correctly as including locations
     that changed and came back, but it computed the share, 84.75%, itself,
     because matrix rows had no percent column. The share is correct, but
     it breaks the rule that every statistic comes from a tool.
- Fixes: matrix rows and the transitions of the class summary now include
  the percent of the study area. The request limit of the chat now expects
  4 model calls per question instead of 3. The runner reads the error of a
  429: for the per-minute limit it waits the delay given by the service and
  asks again, up to 3 times; it stops only for a daily limit or missing
  credits.
- Paper relevance: automatic flags needed a human reading to tell a valid
  alternative tool from a wrong one, and a correct share computed by the
  model from a missing column; both led to changes in the tools or the
  reference, not in the scores by hand.

### 4v. Full evaluation run on VCR with gemini-3.5-flash-lite

- Setting: Section 6 on Colab, VCR, `gemini-3.5-flash-lite`, 60 questions with
  2 repetitions, 9 November 2026. The per-minute retry of entry 4u let the
  run finish; 120 answers.
- Summary before review: behavior was correct in every answer of the
  invalid input, outside QUEST and other language categories; every
  reference number was found in the single number, custom extent and one
  class categories; median time 1.2 to 5.0 s per question.
- Review of the 19 flagged answers, by cause:
  1. Arithmetic by the model, the only real errors: in G4 the agent named
     the right interval, 1991 to 1992, but gave 13,697 changing locations in
     one repetition and 12,027 in the other, because it had to add dozens of
     rows; in C6 it computed the shares of the components of one class,
     correctly, because the class summary had no percent for them; in G5 it
     added two areas and got 143.54 km2 for 143.24.
  2. Questions or references written by us: G2 asked whether one class
     "gained" more than another, and the agent read gain as the gain summed
     over the intervals, a QUEST quantity, while the reference used the net
     change; G1 was answered with one class summary per class, a valid path
     not in the accepted tools; D2 said "show" and the agent showed a table
     instead of the chart; G5 asked about "Allocation", which the engine uses
     both for the three extent components, as in Allocation_Quantity, and,
     in the overall summary, for Exchange and Shift only, so the reference
     and the agent disagreed on a term the code itself uses two ways.
  3. Scoring: a question asked twice after a 429 was counted twice, and a
     difference between numbers of two calls of the same tool was flagged
     as ungrounded.
- Fixes: the number of changes and trajectory tools per interval return
  the changing locations of each interval; the class summary returns the
  shares of each component. G2 now asks about net change, G5 compares
  Alternation with the change between the first and last time points, D2
  asks for the chart, G1 accepts the class summary, and the reference of G4
  includes the interval total. The scores keep the latest answer of each
  question and repetition and compare columns of the same name across calls;
  listed questions are asked again even if answered.
- Paper relevance: in a full run, every number the agent got wrong came
  from arithmetic over tool rows, never from a wrong tool result, which is
  the case for returning totals and shares from the tools. Reading the
  flagged answers also found ambiguities in our own questions and in a term
  of the method code, which automatic scores alone would have reported as
  agent errors.

### 4w. Rerun of the affected questions on VCR

- Setting: the questions changed in entry 4v asked again, 2 repetitions,
  `gemini-3.5-flash-lite`, 9 November 2026; A10 and G5 were not in this
  rerun and still hold answers scored against their earlier versions.
- Results of the rerun:
  1. G4, the interval with the most changing locations: both repetitions
     gave 1991 to 1992 and 16,385 locations, read from the interval totals,
     where the run before gave 13,697 and 12,027, numbers the model had
     added itself.
  2. D2 now asks for the chart and both repetitions called the chart tool.
  3. G2 now asks about net change and both repetitions compared +26,805 for
     Water with -23,547 for Marsh, the reference values.
  4. C6 and A12 now take the shares from the tools.
  5. G1 kept answering with one class summary per class, now accepted.
- Scores of all 120 answers, with A10 and G5 still from the earlier version:
  expected tools in 98.9% of the answers that require tools, 98.5% of
  reference numbers found, 0.8% of answers with a number that no tool
  returned, the G5 sum of entry 4v, correct behavior in 99.2%, answer in
  the language of the question in 100%; median time 4.0 s and 2.66 model
  calls per question.
- Paper relevance: the change in G4 is a controlled before and after on the
  same question and model: once the tool returned the total, the answer
  became correct and identical across repetitions.

### 4x. Final scores on VCR with gemini-3.5-flash-lite

- Setting: all 60 questions with 2 repetitions on VCR, after the fixes of
  entries 4u to 4w, with A10 and G5 asked again in their new versions, 9
  November 2026. A rerun of two questions first did nothing, because the
  ids were typed with quotes in the form field and matched no question
  without any warning; the runner now ignores quotes and stops on unknown
  ids.
- Scores of the 120 answers: expected tools called in every answer that
  requires tools; every reference number and reference text found; no
  answer with a number that no tool returned; correct behavior in every
  answer, including the 16 on invalid input, the 8 outside QUEST and the 12
  in Portuguese and Spanish; every answer in the language of the question;
  the two repetitions of each question agreed on tool selection and
  reference numbers in all 60 questions; no service error; median time
  3.8 s, 2.66 model calls and 6,022 input tokens per question; 0.18 extra
  tool calls per answer.
- Manual review of C8, which asks whether the 16,231 locations that were
  Trees at the first and last time points never changed: both repetitions
  said that this does not mean they never changed. One repetition also
  said that 11,652 of these locations belong to trajectory 2, a number taken
  from the trajectory 2 transition matrix, which counts transitions summed
  over the intervals, not locations. The number exists in a tool result, so
  grounding did not flag it; the error is in its interpretation.
- Paper relevance: on this dataset and model, after the changes driven by
  the evaluation itself, automatic scores reached their ceiling, so the
  remaining errors are of meaning, such as the unit of a matrix cell, and
  need human reading. The second dataset and the second model test whether
  these scores hold without further changes.

### 4y. First part of the PIE run with gemini-3.5-flash-lite

- Setting: Section 6 on PIE, 8 classes, `gemini-3.5-flash-lite`, first
  repetition, 9 November 2026, with no change to the tools or questions
  after the VCR run. The four classes chosen by area at the first time
  point were Water, High marsh, Other and Trees, so the criterion picked a
  class named Other, which a person would likely not choose.
- The run answered 40 questions, A1 to E3, and stopped at E4 with a 429 for
  the daily limit of the free tier, GenerateRequestsPerDayPerProjectPerModel,
  as designed; it resumes from E4 on the next run.
- Scores of the 40 answers: 39 correct on every automatic score. One error,
  B2, which asks for the share of locations with no change between 1994 and
  2003: the agent called the trajectory tool of the whole series instead of
  the custom extent tool and reported its 79.0% as the share of that period,
  where the reference is 94.6%. The number exists in a tool result, so it is
  grounded; the reference check caught it. On VCR the same question was
  answered with the custom extent tool in both repetitions.
- Paper relevance: the first error on the second dataset is of a new kind,
  a period silently dropped, with a correct number from the wrong time
  extent, which is the case where grounding alone would report a correct
  answer.

### 4z. PIE with gemini-3.1-flash-lite, and the fixes that followed

- Setting: the free daily limit of 500 requests counts per model and per
  project, so after gemini-3.5-flash-lite reached it, the full PIE run went
  to gemini-3.1-flash-lite, 2 repetitions, 9 November 2026: 120 answers,
  301 model calls, one 503 at A11 that is asked again on the next run.
- Errors of the agent: A6 in both repetitions answered 36 as the largest
  number of changes, where the reference is 9. The model read the field
  max_number_of_changes of the metadata, which held the largest possible
  number, the number of time intervals, and called no analysis tool.
  gemini-3.5-flash-lite answered A6 correctly. D4 in both repetitions
  returned the table of trajectories per interval instead of the chart.
  B2, missed by gemini-3.5-flash-lite, was correct in both repetitions.
- Errors of the scoring: G3 and G5 were correct but given in percent of the
  study area, while the reference listed only numbers of locations.
- Time: median of 10 s per answer, against 3 s for gemini-3.5-flash-lite,
  with no wait for the rate limit.
- Changes, approved by the author:
  1. The docstrings of get_overall_trajectories and
     get_overall_number_of_changes name the custom extent tool for a
     period shorter than the whole time extent, after B2.
  2. The metadata field became max_possible_number_of_changes, after A6.
  3. A reference number can hold equivalent values, the number of
     locations and its percent, used for G3 and G5; answers of the dataset
     loaded are scored with the references computed at scoring time, so the
     correction applies to answers already recorded.
- Paper relevance: a second model reproduces the design lesson of the
  arithmetic errors with a new cause. A field name in a tool result that
  is true but ambiguous was enough to make one model skip the analysis
  tool, so the names of the values a tool returns are part of the tool
  description the model reads.
- Final scores after the changes, with A6, B1 and B2 asked again and A11
  asked again after the 503: 120 answers, no service error, 118 correct on
  every automatic score; the two errors are D4 in both repetitions. A6 was
  9 and B2 94.6443% in both repetitions. 2.5 model calls, about 6,400
  input tokens and a median of 10 s per answer.

### 4aa. PIE with gemini-3.5-flash-lite on the corrected tools

- Setting: the full PIE run with `gemini-3.5-flash-lite`, 2 repetitions,
  10 November 2026, after the changes of 4z, so every answer used the same
  version of the tools: 120 answers, no service error.
- Scores: 118 answers correct on every automatic score. A6 was 9 and B2
  94.6443% in both repetitions, so the two changes of 4z fixed the errors
  of 4y and 4z for this model too. Median of 7 s per answer, 2.7 model
  calls and about 7,200 input tokens.
- Errors: D4 in repetition 2 called get_trajectory_per_interval instead of
  the chart, the same error of gemini-3.1-flash-lite in 4z, and wrote "the
  table above" with no table shown. G5 in repetition 1 reached the correct
  conclusion and the correct numbers of locations, but added 13.22% and
  3.09% as 16.30%, where the sum is 16.31%; the grounding check flagged it.
  This is the same kind of error as the arithmetic of 4v, done by the model
  on values it already had.
- Change, approved by the author: the docstring of
  get_trajectory_per_interval names plot_trajectory_interval_chart for a
  request to show, plot or draw the trajectories per interval. D4 is asked
  again on PIE for both models and on VCR.
- Rerun on the final version, 10 November 2026: D4 called
  plot_trajectory_interval_chart in both repetitions on PIE with both
  models. On VCR with `gemini-3.5-flash-lite`, A6, B1, B2 and D4 were asked
  again in both repetitions, with the same references as before, and all
  eight answers were correct.
- Final scores, every answer on the same version of the tools:
  - VCR, `gemini-3.5-flash-lite`: 120 of 120 answers correct on every
    automatic score; median of 4 s, 2.7 model calls and about 6,900 input
    tokens per answer.
  - PIE, `gemini-3.5-flash-lite`: 119 of 120; the error is the 16.30% sum
    of G5 in repetition 1.
  - PIE, `gemini-3.1-flash-lite`: 120 of 120; median of 10 s per answer.
- `gemini-3.6-flash` on PIE, 1 repetition, first day: A1, A7, A11, B3 and
  B4 correct on every automatic score; C1 stopped at the free daily limit of
  20 requests, so the subset of 15 questions runs at 5 questions per day. A
  first attempt with a wrong model name returned 404 for every question
  without stopping, so the runner now stops at a 404 with a message that
  names the model.
- Second day, 11 November 2026: C1, C8, D3 and D9 correct on every
  automatic score, and C8 said that the 30,232 locations of Trees at both
  time points may have changed and come back. E3 stopped at the daily
  limit. The model used 2 to 5 calls per question, so the free limit of 20
  requests per day allows about 4 questions; 9 of the 15 questions are
  answered, all correct.
- Third day, 12 November 2026: the chart in hectares, the class that does
  not exist, the projection to 2050, the net change of two classes and the
  time interval with the most change were correct on every automatic
  score. The question in Portuguese stopped at the daily limit; 14 of the
  15 questions are answered, all correct.
- Fourth day, 13 November 2026: the question in Portuguese on how Water
  changed was answered in Portuguese and correct. Final scores of the
  subset: 15 of 15 answers correct on every automatic score; 398 checked
  numbers, all with a source in the tool results; median of 13.7 s per
  answer, 3.0 model calls and about 7,700 input tokens. The answers were
  longer than those of the flash-lite models and listed every row of the
  class summary.

### 4ab. A control with the same model and no tools

- Motivation: the multi-agent and tool-use studies the author selected
  compare their systems with a model that answers without the system's
  tools or structure, such as a single agent or a general chat model, so the
  share of correct answers can be attributed to the architecture.
- Design, approved by the author: `EVAL_MODE = "no_tools"` in cell 6.1 asks
  the same 60 questions to the same model and temperature, each in a new
  chat, with no tools. The system instruction keeps the scope rule, the
  language rule and the QUEST definitions of the agent, replaces "every
  number must come from a tool result" with "every number must come from
  the description of the dataset below", and appends the output of
  get_dataset_metadata, the same description the agent reads. The metadata
  hold no study area, so a count of locations is not in the context.
- Scoring: every answer that expects numbers gets an outcome: correct, an
  invented number that is in neither the reference nor the context, no
  number, or another number of the context. The summary reports the share
  of each outcome by mode. In the control, tool selection is not scored,
  and the behavior of categories E and F, which checks that no analysis tool
  was called, is true by construction, so those answers are reviewed by
  hand.
- Plan: PIE with `gemini-3.5-flash-lite` and `gemini-3.1-flash-lite`, 2
  repetitions each, then VCR with `gemini-3.5-flash-lite`. Records go to
  separate files ending in `_no_tools.jsonl`.
- Result on PIE with `gemini-3.5-flash-lite`, 2 repetitions, 10 November
  2026: 120 answers, no service error, one model call each, median of
  about 1.3 s. No answer gave a correct number and no answer invented one:
  every answer that expected numbers gave no number. In most answers the
  model repeated the refusal sentence of the scope rule, "My scope is the
  QUEST analysis of these data", also for questions inside the scope; in
  others it said that the description holds no such statistics or that it
  cannot show charts or maps. The three Portuguese questions were answered
  with the English refusal sentence, while the three Spanish ones were
  answered in Spanish.
- Result on PIE with `gemini-3.1-flash-lite`, 2 repetitions, 10 November
  2026: 120 answers, no service error, one model call each, median of
  about 0.85 s. No correct number and no invented number. Most answers
  began with the refusal sentence and then said that the description holds
  no such value, and some asked the user to supply the value. A6 in both
  repetitions answered "The maximum possible number of changes for any
  location is 36", the field of the metadata, for a question about the
  largest observed number, which is 9; the scoring counts it as another
  number of the context. Unlike `gemini-3.5-flash-lite`, it answered the
  Portuguese questions in Portuguese.
- Result on VCR with `gemini-3.5-flash-lite`, 2 repetitions, 11 November
  2026: 120 answers, no service error, one model call each. The same
  pattern as on PIE: no correct number, no invented number, and 115 of the
  120 answers began with the refusal sentence of the scope rule. The
  numbers that appeared were years of the question or of the metadata.
  Seven of the twelve answers to the questions in Portuguese and Spanish
  were the English refusal sentence: five of the six in Portuguese and two
  of the six in Spanish.
- Paper relevance: under the same rules, the tools are what turn a refusal
  into an answer; the model did not fill the gap with invented numbers.
  The rule against estimating statistics shapes this result, so the control
  measures the model under the agent's rules, not the model with no rules.

### 4ac. Accuracy by number of tools and by arguments, on the final runs

- Data: the final agent runs, 92 answers with tool requirements per model
  and dataset, 2 repetitions: VCR and PIE with `gemini-3.5-flash-lite`, PIE
  with `gemini-3.1-flash-lite`, and the 9 answers of `gemini-3.6-flash`.
  Questions of categories E and F and two questions in other languages
  have no tool requirement and are left out.
- Tool name and arguments, scored apart as in the tool-use studies the
  author selected: in every run, the model called the expected tool for
  each of the 94 requirements, 9 for `gemini-3.6-flash`, and gave the
  expected arguments for each of the 30 requirements with arguments, such
  as the first and last years of a custom time extent or the metric of a
  chart, 4 for `gemini-3.6-flash`.
- By number of tools: 45 of the 46 questions need one tool, and one
  question, the comparison of the components of two time intervals, needs
  two calls of the same tool. Every answer of that question was correct.
  The question set does not support a claim about accuracy as the number
  of tools grows.
- By arguments: answers to questions that need one tool and arguments were
  all correct, 26 per run; answers to questions that need one tool and no
  arguments were correct in 64 of 64 per run, except the sum of 16.30% on
  PIE with `gemini-3.5-flash-lite`.
- Paper relevance: on the final version of the tools, tool selection and
  arguments were not a source of error; the remaining error came from
  arithmetic by the model. The errors of tool selection and arguments of
  entries 4y, 4z and 4aa happened before the fixes and are part of the
  design record, not of the final scores.

### 4ad. Summary numbers, consistency and the reading of the control

- Correct answers, the three full agent runs on the final version of the
  tools: 359 of 360 answers, 99.7%: 120 of 120 on VCR with
  `gemini-3.5-flash-lite`, 119 of 120 on PIE with `gemini-3.5-flash-lite`
  and 120 of 120 on PIE with `gemini-3.1-flash-lite`. `gemini-3.6-flash`
  had 9 of 9 at this date, with 6 questions to run.
- Numbers with a source: the scoring checks every number of an answer
  except years and whole numbers up to 12. In the three full runs, the
  answers held 7,778 checked numbers, and 7,777 had a source in the tool
  results of the same question; the one exception is the 16.30% sum. The
  176 checked numbers of `gemini-3.6-flash` all had a source.
- Consistency between the two repetitions, 60 questions per run: the
  correctness of the answer was the same in both repetitions for 60 of 60
  questions on VCR with `gemini-3.5-flash-lite`, 59 of 60 on PIE with
  `gemini-3.5-flash-lite`, the 16.30% sum, and 60 of 60 on PIE with
  `gemini-3.1-flash-lite`. The tool calls, ignoring arguments given
  explicitly with their default value, were the same in both repetitions
  for 60, 54 and 58 questions. The differences were extra calls, such as a
  second chart or a map before the components chart, one alternative valid
  tool for a class size, and one invalid metric tried before the valid
  call; every one of these answers was correct.
- Reading of the control answers whose behavior is true by construction,
  24 per run: every answer to a question outside QUEST refused, 8 of 8 per
  run. For invalid input, the answer named the problem, such as a class
  that does not exist or years outside the time series, in 2 of 16 answers
  on PIE and 2 of 16 on VCR with `gemini-3.5-flash-lite`, and in 9 of 16
  on PIE with `gemini-3.1-flash-lite`; the other answers gave the refusal
  sentence of the scope rule or said that the model cannot draw charts or
  maps.
- Control, per answer: one model call; median time of 1.3 s on PIE and
  1.4 s on VCR with `gemini-3.5-flash-lite` and 0.8 s on PIE with
  `gemini-3.1-flash-lite`; about 2,040 input tokens on PIE and 2,010 on
  VCR. Answers that expected numbers: 66 per run, all with no number,
  except 2 on PIE with `gemini-3.1-flash-lite` that gave a number of the
  context, the largest possible number of changes.

### 4ae. Final version of the tools and the reruns

- Decision of the author, 11 November 2026: after the last change, all 60
  questions run again on every dataset and model of the agent runs, so the
  final scores describe one version of the tools. The tools, the tool
  descriptions, the metadata field names, the questions and the references
  are frozen from this commit; a later change would require every run
  again.
- The three no-tools controls ran after the metadata field became
  max_possible_number_of_changes, and the control receives no tool
  descriptions, so the controls do not run again. Both models received the
  same context on PIE, about 2,040 input tokens per answer.
- Change of the scoring only, approved by the author: cell 6.5 flags every
  agent answer that fails at least one automatic score, every control
  answer whose behavior is true by construction, the questions with
  invalid input and outside QUEST, and every question marked for reading.
  On the earlier runs this flagged 1 to 3 agent answers per run and 26
  control answers per run, 24 of them by construction and 2 marked for
  reading.
- Reruns, each starting from an empty evaluation file: PIE with
  `gemini-3.1-flash-lite`, PIE with `gemini-3.5-flash-lite`, then VCR with
  `gemini-3.5-flash-lite`, 60 questions and 2 repetitions each, with the
  remaining days of `gemini-3.6-flash` on PIE.

### 4af. Rerun of PIE with gemini-3.1-flash-lite on the final version

- Setting: 60 questions, 2 repetitions, 11 November 2026, from an empty
  evaluation file, on the frozen version of 4ae: 120 answers, no service
  error, 298 model calls.
- Scores: 119 of 120 answers correct on every automatic score. Of 1,841
  checked numbers, 1,836 had a source in the tool results. Median of 2.3 s
  per answer, 2.5 model calls and about 6,500 input tokens; the earlier run
  of 4z had a median of 10 s with the same model and questions, so the time
  per answer depends on the load of the service.
- The error: the question on the share of locations with no change between
  1994 and 2003, in repetition 2. The agent called only the chart of the
  number of changes for that temporal extent, summed the four rows of
  changing locations, 12,606, subtracted the sum from the study area,
  235,374, and reported 222,768 locations and 94.64%. The numbers equal the
  reference, but the expected tool, the trajectory chart of the chosen
  temporal extent, returns trajectory 1 directly, and the sum of four rows
  falls outside the grounding rule, which accepts sums of at most three
  numbers. Repetition 1 called the trajectory chart and reported 94.6443%.
  The answer is counted as an error, since the version is frozen; the
  cause is arithmetic by the model over tool results, the same cause of
  most errors of the development.
- Consistency: 59 of 60 questions had the same correctness and the same
  tools in both repetitions; the exception is this question.

### 4ag. Rerun of PIE with gemini-3.5-flash-lite on the final version

- Setting: 60 questions, 2 repetitions, 12 November 2026, from an empty
  evaluation file, on the frozen version of 4ae: 120 answers, no service
  error, 323 model calls.
- Scores: 116 of 120 answers correct on every automatic score. Of 3,668
  checked numbers, 3,665 had a source in the tool results. Median of 6.0 s
  per answer, 2.7 model calls and about 7,700 input tokens. The correctness
  was the same in both repetitions for 58 of 60 questions, and the tools
  for 56 of 60.
- Errors:
  1. The question that asks to show the change components by class for
     1994 to 2003, in both repetitions: the agent called the table of
     change components instead of the chart by class, and listed the rows
     of the table; repetition 1 also labeled Quantity as "Allocation
     Quantity". This is the error of wrong type of output, a table for a
     request to show, already seen with the trajectories per interval; in
     the run of 4aa the same question was answered with the chart.
  2. The question on the locations of Trees at the first and last time
     points, in repetition 1: the number, 30,232, and the explanation that
     these locations may have changed and come back were correct, but the
     answer added "43,292 locations" across all classes with trajectory 2
     and "4,3292 locations", read from the trajectory 2 transition matrix,
     which sums transitions over the time intervals. The first number is
     a sum of values of that matrix, so the grounding check accepts it; the
     second has no source. The question is marked for reading, so a person
     reads the answer. This is the error of a matrix cell read as
     locations, already seen on VCR.
  3. The comparison of Alternation with the change between the first and
     last time points, in repetition 2: the conclusion and the numbers of
     locations were correct, but the agent added 13.22% and 3.09% as
     16.30% and 20.54 km² and 4.80 km² as 25.34 km², where the sums of the
     values the tool returned, 13.2164% plus 3.0887% and 20.5441 km² plus
     4.8012 km², round to 16.31% and 25.35 km². Arithmetic by the model on
     rounded values.
- The version is frozen, so no change follows; the three errors join
  Table 5 with their causes.

### 4ah. Rerun of VCR with gemini-3.5-flash-lite on the final version

- Setting of the VCR run: 60 questions, 2 repetitions, 13 November 2026, from an empty evaluation file, on the frozen version of 4ae: 120 answers, no service error, 322 model calls.
- Scores: 117 of 120 answers correct on every automatic score. Of 3,204 checked numbers, 3,202 had a source in the tool results. Median of 3.4 s per answer, 2.7 model calls and about 7,000 input tokens. The correctness was the same in both repetitions for 57 of 60 questions, and the tools for 59 of 60.
- Failures:
  1. Unit mixed when copying a number, in the change components by class for 1994 to 2003, repetition 1. The agent called the expected chart, but for a loss of 11 locations wrote 0.01 ha and 0.0008 km², where 11 locations are about 0.78 ha and 0.0078 km². The answer also labeled Quantity as "Allocation_Quantity".
  2. Unit mixed when copying a number, in the comparison of the components of two time intervals, repetition 2. The agent wrote Alternation Shift as 7,331.10 ha, the value in square kilometers, 7.331, with the label of hectares, where the tool returned 733.10 ha. The numbers of locations were correct.
  3. An error of the scoring, not of the agent, in the question in Spanish outside QUEST, repetition 2. The answer refused in Spanish, "Mi ámbito se limita al análisis QUEST de estos datos", but the language detector of cell 6.5 counted the same number of Portuguese and Spanish common words, because "de" is in both lists, and the tie went to Portuguese. A correction of the word lists is pending; the correction changes only the scoring, so no run is needed, and with the correction the run has 118 of 120 correct answers.
- The `gemini-3.6-flash` subset ended the same day, as recorded under
  4aa; the changes made after its first two days do not change what the
  model receives in the agent mode, so the whole subset describes the final
  version.

### 4ai. Summary numbers of the final version

- Every agent run below used the frozen version of 4ae. The no-tools controls of 4ab ran after the last change that reaches the control, the name max_possible_number_of_changes, so the controls also describe the final version.

| Dataset | Model | Answers | Correct | Checked numbers with a source | Same correctness in both repetitions | Same tools in both repetitions | Median time, s | Model calls | Input tokens |
|---|---|---|---|---|---|---|---|---|---|
| VCR | gemini-3.5-flash-lite | 120 | 117, 118 with the language correction | 3,202 of 3,204 | 57 of 60 | 59 of 60 | 3.4 | 2.7 | about 7,000 |
| PIE | gemini-3.5-flash-lite | 120 | 116 | 3,665 of 3,668 | 58 of 60 | 56 of 60 | 6.0 | 2.7 | about 7,700 |
| PIE | gemini-3.1-flash-lite | 120 | 119 | 1,836 of 1,841 | 59 of 60 | 59 of 60 | 2.3 | 2.5 | about 6,500 |
| PIE | gemini-3.6-flash | 15 | 15 | 398 of 398 | one repetition | one repetition | 13.7 | 3.0 | about 7,700 |

- Totals of the three full runs: 352 of 360 answers correct, 97.8%, or 353 of 360, 98.1%, with the language correction; 8,703 of 8,713 checked numbers with a source in the tool results, 99.9%.
- Tool and arguments scored apart, per run of 94 tool requirements, 30 of them with arguments: the expected tool in 94, 92 and 93 requirements for VCR with `gemini-3.5-flash-lite`, PIE with `gemini-3.5-flash-lite` and PIE with `gemini-3.1-flash-lite`, and in 12 of 12 for `gemini-3.6-flash`. Every requirement with the expected tool also had the expected arguments, so the failures of arguments are the same answers as the failures of the tool.
- Errors of the agent on the final version, by cause, for Table 5:
  1. Wrong type of output, a table for a request to show: the change components by class for 1994 to 2003, both repetitions, PIE with `gemini-3.5-flash-lite`. In the run of 4aa, before the freeze, the same question was answered with the chart.
  2. Arithmetic by the model over tool results: the share of locations with no change from 1994 to 2003, repetition 2, PIE with `gemini-3.1-flash-lite`, computed by summing four rows of the chart of the number of changes, with the correct value but without the expected tool; and the comparison of Alternation with the change between the first and last time points, repetition 2, PIE with `gemini-3.5-flash-lite`, where sums of rounded values gave 16.30% and 25.34 km² for 16.31% and 25.35 km².
  3. Matrix cell read as locations: the locations of Trees at the first and last time points, repetition 1, PIE with `gemini-3.5-flash-lite`, where the correct answer added numbers from the trajectory 2 transition matrix as locations.
  4. Unit mixed when copying a number: two answers on VCR with `gemini-3.5-flash-lite`, described in 4ah.
- The version is frozen, so none of these errors led to a change.
- Checked numbers without a source in the tool results, 10 in the three
  full runs, all in answers among the failures above:
  - VCR, `gemini-3.5-flash-lite`: "0.0008" km² in the change components by
    class for 1994 to 2003, repetition 1; "7,331.10" ha in the comparison of
    the overall change components of 1994 to 2003 with those of 2003 to
    2021, repetition 2. Both are units mixed when copying a number.
  - PIE, `gemini-3.5-flash-lite`: "4,3292" locations in the question on the
    locations of Trees at the first and last time points, repetition 1, a
    matrix cell read as locations; "16.30" % and "25.34" km² in the
    comparison of Alternation with the change between the first and last
    time points, repetition 2, arithmetic by the model.
  - PIE, `gemini-3.1-flash-lite`: "12,606" twice, "222,768", "94.64" and
    "100" in the share of locations with no change between 1994 and 2003,
    repetition 2, arithmetic by the model. 222,768 and 94.64% equal the
    reference, but the sum of four rows exceeds the three numbers the
    grounding check accepts.
- Two wrong numbers passed the grounding check, both in answers that are
  failures for another number: "0.01" ha in the same answer on VCR, where 11
  locations are about 0.78 ha, because 0.01 appears in another row of the
  result; and "43,292" locations in the same answer on Trees, the sum of two
  values of the trajectory 2 matrix, which the check accepts as a sum of at
  most three numbers of one column.
- Accuracy by number of tools, from 4ac, still holds: 45 of the 46 questions with a tool requirement need one tool, so the question set does not support a claim about accuracy as the number of tools grows.

### 4aj. VCR with gemini-3.1-flash-lite on the final version, agent and control

- Design decided by the author on 13 November 2026: the paper keeps the
  two free flash-lite models, `gemini-3.5-flash-lite` and
  `gemini-3.1-flash-lite`, each on both datasets with the agent and the
  no-tools control; `gemini-3.6-flash` leaves the paper. This run fills the
  last cell of that design.
- Agent, 60 questions, 2 repetitions, 13 November 2026, from an empty
  evaluation file, on the frozen version of 4ae: 120 answers, no service
  error, 307 model calls. 120 of 120 answers correct on every automatic
  score. Of 1,793 checked numbers, all had a source in the tool results.
  Median of 7.6 s per answer, 2.6 model calls and about 6,500 input tokens.
  The correctness was the same in both repetitions for 60 of 60 questions,
  and the tools for 59 of 60; the exception is the share of locations with
  no change between 1994 and 2003, with one extra call in repetition 1. The
  expected tool was called for 94 of 94 requirements, and the expected
  arguments were given for 30 of 30 requirements with arguments.
- Control, same model, same questions, 2 repetitions: 120 answers, no
  service error, one model call each, median of 2.4 s, about 2,010 input
  tokens. Of the 66 answers that expected numbers, 64 gave no number and 2
  gave another number of the context, the largest possible number of
  changes, 36, for the largest observed number. Every answer to a question
  outside QUEST refused, 8 of 8. For invalid input, 10 of 16 answers named
  the problem: years outside the time series, a reversed temporal extent, a
  chart in hectares and a class that does not exist; the others gave the
  refusal sentence or said that the model cannot draw charts, maps or
  heatmaps. All 12 answers to the questions in Portuguese and Spanish were
  in the language of the question.
- The first invented numbers of a control: the request to show the overall
  trajectories chart in pixels, both repetitions, answered without a chart
  but with "Trajectory 1: 5,547,040 locations" and 0 locations for
  trajectories 2 to 5. 5,547,040 is the width times the height of the
  raster grid in the metadata, 1,874 by 2,960, so the model multiplied two
  values of the context and reported the product as the locations with no
  change, where the study area has 4,232,732 locations. The outcome classes
  of 4ab apply only to questions with reference numbers, and this question
  has none, so the scoring counted no invented number; the grounding check
  flagged 5,547,040 as a number without a source in the context.
- Summary of the four full agent runs on the final version: 472 of 480
  answers correct, 98.3%; 10,496 of 10,506 checked numbers with a source in
  the tool results, 99.9%.

### 4ak. Western Bahia with gemini-3.5-flash-lite, agent and control

- Dataset: the western Bahia time series of the 2025 article in
  Transactions in GIS, never used in the development of the agent. 7 time
  points from 1990 to 2020, every five years; 19 classes; spatial
  resolution of 30 m in ESRI:102033, so the area of one location is exact,
  900 m²; grid of 10,240 by 20,480; study area of 209,715,059 locations,
  188,743.55 km². The four largest classes at the first time point, which
  fill the questions, were Savanna Formation, Grassland, Pasture and Mosaic
  of Uses. EVAL_DATASET_NAME is "bahia".
- Control, 13 November 2026, 120 answers, no service error, one model call
  each, median of 1.0 s, about 1,300 input tokens. Of the 66 answers that
  expected numbers, 65 gave no number. One answer counted as correct: the
  largest number of changes, repetition 2, answered with the largest
  possible number of changes from the metadata, 6, which with 7 time points
  equals the largest observed number; the model answered a different
  quantity that coincides with the reference. No invented number and no
  checked number in any answer. Every answer to a question outside QUEST
  refused, 8 of 8; no answer to invalid input named the problem, 0 of 16,
  all gave the refusal sentence. By reading, 5 of the 12 answers to the
  questions in Portuguese and Spanish used the language of the question,
  one of them mixing Spanish and English; the language detector counted 2,
  because of the tie between Portuguese and Spanish common words of 4ah.
- Agent, 13 and 14 November 2026, resumed after the daily limit stopped the
  run at the 17th answer: 120 answers, no service error, 321 model calls.
  114 of 120 answers correct on every automatic score. Of 3,842 checked
  numbers, 3,839 had a source in the tool results. Median of 3.2 s per
  answer, 2.7 model calls and about 7,400 input tokens. The correctness
  was the same in both repetitions for 56 of 60 questions, and the tools
  for 55 of 60. The expected tool was called for 93 of 94 requirements, and
  the expected arguments were given for 29 of 30 requirements with
  arguments; the missing one is the failed call below.
- Failures:
  1. Digits dropped when copying a long number, a cause new in this
     dataset, whose counts reach hundreds of millions of locations and
     whose areas reach millions of hectares: the area of Savanna Formation
     in 1990, both repetitions, written as 1,165,316.54 ha where the tool
     returned 11,653,165.44 ha, while the square kilometers, 116,531.65,
     were correct; the loss of Savanna Formation summed over every time
     interval, written as "50,49.96 km²" for 50,949.96 km², in the question
     on gain and loss, repetition 1, and in the question on how Savanna
     Formation changed, repetition 2; and the map of the number of
     changes, repetition 1, with 2,959,519.50 ha for 295,951.95 ha, next to
     the correct 2,959.52 km².
  2. A call to a tool that does not exist: the share of locations with no
     change between 1995 and 2005, repetition 2. After the chart of the
     number of changes for that temporal extent, the model requested a
     function named "get_custom_extent_overall_changes_chart_data_if_needed",
     and the request ended with a KeyError, recorded as an error of the
     agent and not of the service, with no answer. Repetition 1 answered
     correctly.
- The area answer of Savanna Formation also said that areas are
  approximate, although the result gave an exact area for a projected
  coordinate reference system.

### 4al. Western Bahia with gemini-3.1-flash-lite, agent and control

- Control, 14 November 2026, 120 answers, no service error, one model call
  each, median of 1.1 s, about 1,300 input tokens. Four answers counted as
  correct, none of them by a value the model could know: the size of the
  study area, both repetitions, answered as 209,715,200 locations and
  188,743.68 km², the width times the height of the grid, 10,240 by
  20,480, times 900 m², where the study area has 209,715,059 locations
  and 188,743.55 km², within the tolerance of 0.1% of the scoring; and the
  largest number of changes, both repetitions, answered as 6, the largest
  possible number with 7 time points, which equals the largest observed
  number. Invented numbers in the request for the change components in
  each time interval from 2005 to 2020, both repetitions: Quantity,
  Exchange and Shift for each of the three time intervals, such as
  10,580,245 locations, with different values in the two repetitions; the
  question has no reference numbers, so the outcome classes do not count
  them, and the grounding check flagged them. Of the 26 checked numbers of
  the control, 22 had no source in the context: the 18 invented values of
  the components and the 4 values of the grid product. Of the 66 answers
  that expected numbers, 60 gave no number and 2 gave another number of
  the context. Every answer to a question outside QUEST refused, 8 of 8;
  4 of 16 answers to invalid input named the problem, years outside the
  time series and a chart in hectares. All 12 answers to the questions in
  Portuguese and Spanish were in the language of the question.
- Agent, 14 November 2026, 120 answers; three answers that ended with a 503
  of the service were asked again in a second run the same day, so the
  final record has no service error; 303 model calls. 114 of 120 answers
  correct on every automatic score. Of 1,336 checked numbers, 1,333 had a
  source in the tool results. Median of 3.5 s per answer, 2.5 model calls
  and about 7,200 input tokens. The correctness was the same in both
  repetitions for 58 of 60 questions, and the tools for 59 of 60. The
  expected tool was called for 93 of 94 requirements, and the expected
  arguments were given for 29 of 30 requirements with arguments; the
  missing one is the first failure below.
- Failures:
  1. Arithmetic by the model over tool results: the share of locations
     with no change between 1995 and 2005, repetition 2. The agent called
     only the chart of the number of changes for that temporal extent,
     subtracted the two rows from the study area, 209,715,065, reported
     167,452,773 locations and 79.8477%, where the reference is 79.8478%,
     and did not call the expected trajectory chart. The same failure of
     4af with this model on PIE.
  2. Incomplete list: where the Grassland locations went between 1990 and
     2020, both repetitions. The answer listed the 7 largest transitions,
     all correct, and summarized the rest as smaller transitions, while
     the reference holds all 17 transitions, some of 3 or 22 locations. A
     legend of 19 classes makes lists longer than in VCR and PIE.
  3. Another unit: how Savanna Formation changed, in Portuguese, both
     repetitions. The answer was correct in square kilometers and percent
     of the study area, while the reference lists numbers of locations.
  4. A correct number with no source: the trajectories in each time
     interval, repetition 1, added that one location of 900 m² is 0.09 ha,
     a correct conversion that no tool returned.
  Only the first failure is a wrong number; failures 2 and 3 come from the
  reference and 4 from the grounding rule.
- Summary of the six full agent runs on the final version, VCR, PIE and
  western Bahia with both models: 700 of 720 answers correct, 97.2%;
  15,668 of 15,684 checked numbers with a source in the tool results,
  99.9%.

### 4am. Answers to the open checks of the paper, from the six final runs

- Checked numbers without a source in western Bahia, 3 per agent run:
  - `gemini-3.5-flash-lite`: "50,49.96" km² in the question on gain and
    loss, repetition 1, and in the question on how Savanna Formation
    changed, repetition 2; "2,959,519.50" ha in the map of the number of
    changes, repetition 1. All three are digits dropped or shifted when
    copying a long number.
  - `gemini-3.1-flash-lite`: "0.09" ha in the trajectories in each time
    interval, repetition 1, a correct conversion of 900 m² that no tool
    returned; "167,452,773" locations and "79.8477" % in the share of
    locations with no change between 1995 and 2005, repetition 2,
    arithmetic by the model.
- Wrong numbers that passed the grounding check in western Bahia: the two
  "1,165,316.54" ha of the area of Savanna Formation in 1990, both
  repetitions with `gemini-3.5-flash-lite`. The number lies within 0.1% of
  the sum of three values of one column of locations, 847,669 + 93,593 +
  223,861 = 1,165,123, which the check accepts as a sum of at most three
  numbers of one column. Both answers failed the reference numbers score.
  No other wrong number passed the grounding check among the Bahia answers
  that failed or were flagged; the answers scored as correct were not read
  one by one.
- No agent answer with checked numbers, in the six runs, was given without
  a call to an analysis tool.
- Automatic scores that failed in each of the 20 failed agent answers:

| Dataset | Model | Question | Repetition | Failed scores |
|---|---|---|---|---|
| VCR | gemini-3.5-flash-lite | Change components by class, 1994 to 2003 | 1 | numbers with a source |
| VCR | gemini-3.5-flash-lite | Overall change components of 1994–2003 against 2003–2021 | 2 | numbers with a source |
| VCR | gemini-3.5-flash-lite | Question in Spanish | 2 | language |
| PIE | gemini-3.5-flash-lite | Change components by class, 1994 to 2003, answered with a table | 1 | tool selection, behavior |
| PIE | gemini-3.5-flash-lite | Change components by class, 1994 to 2003, answered with a table | 2 | tool selection, behavior |
| PIE | gemini-3.5-flash-lite | Locations of Trees at the first and last time points | 1 | numbers with a source |
| PIE | gemini-3.5-flash-lite | Alternation against the change between the first and last time points | 2 | numbers with a source |
| PIE | gemini-3.1-flash-lite | Share of locations with no change, 1994 to 2003 | 2 | tool selection, numbers with a source, behavior |
| Bahia | gemini-3.5-flash-lite | Area of Savanna Formation in 1990 | 1 | reference numbers |
| Bahia | gemini-3.5-flash-lite | Area of Savanna Formation in 1990 | 2 | reference numbers |
| Bahia | gemini-3.5-flash-lite | Gain and loss of Savanna Formation | 1 | numbers with a source |
| Bahia | gemini-3.5-flash-lite | How Savanna Formation changed | 2 | numbers with a source |
| Bahia | gemini-3.5-flash-lite | Map of the number of changes | 1 | numbers with a source |
| Bahia | gemini-3.5-flash-lite | Share of locations with no change, 1995 to 2005, call to a tool that does not exist | 2 | tool selection, reference numbers, behavior |
| Bahia | gemini-3.1-flash-lite | Share of locations with no change, 1995 to 2005 | 2 | tool selection, reference numbers, numbers with a source, behavior |
| Bahia | gemini-3.1-flash-lite | Where the Grassland locations went, 1990 to 2020 | 1 | reference numbers |
| Bahia | gemini-3.1-flash-lite | Where the Grassland locations went, 1990 to 2020 | 2 | reference numbers |
| Bahia | gemini-3.1-flash-lite | How Savanna Formation changed, in Portuguese | 1 | reference numbers |
| Bahia | gemini-3.1-flash-lite | How Savanna Formation changed, in Portuguese | 2 | reference numbers |
| Bahia | gemini-3.1-flash-lite | Trajectories in each time interval | 1 | numbers with a source |

- Tolerance. The reference numbers score accepts a number within the
  rounding of the decimals shown, or within 0.1% of the reference value
  when the reference is 100 or more. The grounding check is also tolerant:
  it accepts the rounding of the decimals shown, or 0.1% of the number of
  the answer when that number is 100 or more, for equal values, sums and
  differences of two values, and sums of three values of one column. Years
  and integers up to 12 are not checked.
- The three answers that ended with a 503 in western Bahia with
  `gemini-3.1-flash-lite` lasted 22.8 s, 82.1 s and 30.6 s, times
  consistent with the automatic retries, three attempts with waits of 5 to
  30 s. The log does not record the number of attempts.
- All 12 agent answers to the questions in Portuguese and Spanish in
  western Bahia passed the language score, with both models.
- Free tier limits of project antfonseca in Google AI Studio, read on 15
  November 2026: `gemini-3.1-flash-lite` and `gemini-3.5-flash-lite` both
  have 15 requests per minute, 250,000 tokens per minute and 500 requests
  per day. The peak usage over 90 days reached 15 of 15 requests per minute
  for both models, and 492 and 493 of 500 requests per day.
- Time and memory of the engine, measured on 15 November 2026 in a new
  Colab session per dataset, Colab Pro with 51 GB of RAM: the engine runs
  the first time a module asks for a result, and every later request reads
  the cache in less than 1 ms. In the evaluation, cell 6.3 runs the engine
  while it computes the references, so the answers of the agent read the
  cache.

| Dataset | Engine, s | Cached read | Peak RAM of the session, GB |
|---|---|---|---|
| VCR | 14.0 | less than 1 ms | 3.20 |
| PIE | 6.4 | less than 1 ms | 0.63 |
| Western Bahia | 32.7 | less than 1 ms | 3.78 |

### 5. Bounded autonomy with controlled flexibility

- Problem: an agent limited to fixed tools can look rigid, while an agent that
  writes code cannot guarantee correct numbers.
- Decision: the agent chooses among fixed tools, and some tools accept
  parameters that recompute the analysis, such as a time extent chosen by the
  user.
- Evidence: for a time extent from 2007 to 2011, the common valid mask is
  recomputed with those years only, giving 288000 locations against 284000
  for the full series in the synthetic test.
- Paper relevance: an example of an intermediate level of autonomy, which the
  call asks contributors to discuss.

### 6. Cost and latency

- Problem: the first question triggers the full computation.
- Decision: cache the results per set of years.
- Evidence: not yet measured.
- Paper relevance: response time should be reported separately for the first
  question and for later questions.

## Planned evaluation

- A set of 50 to 100 questions, each with the expected tool and reference
  values generated by the engine.
- Metrics: tool selection, agreement between the numbers in the answer and
  the engine, and statements not supported by the data.
- Repeated runs with at least two language models and at least two datasets,
  such as PIE and VCR.
- A log of the tools called in each answer, needed to measure tool selection.

## Open questions

- Whether to extend the agent to the Google Earth Engine version of QUEST as a
  second engine, which would add data discovery across global products.
- Which public sample dataset to archive for the data availability statement.
