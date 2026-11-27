Feature: Yumon Gherkin (loop1 fine-tuned on procedural Gherkin), f32 / int8 / int4 on WebGPU
  Needs public/models/yumon-gherkin-proc-loop1 from yumon-pet export_dec_safetensors (model.safetensors,
  reference.json with rawCases, eval.json), then npm run quantize:yumon -- public/models/yumon-gherkin-proc-loop1.
  The model writes plain continuations: prompts are [BOS] text, with no Human:/Yumon: labels.

  Scenario: Raw continuations and held-out loss, f32 / int8 / int4
    Given the Yumon comparison page is open in raw mode with "backend=webgpu&model=/models/yumon-gherkin-proc-loop1/&max=60"
    When I start the comparison
    And the comparison has finished
    Then the f32 raw continuations match Burn's
    And the f32 held-out loss matches Burn's
    And int8 adds less than 0.01 and int4 less than 0.05 to the held-out loss
    And I record the comparison as "yumon-gherkin-webgpu"
    And I save a screenshot of the comparison as "yumon-gherkin-webgpu"
