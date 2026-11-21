Feature: Quantized Yumon weights (int8, int4) next to f32
  Needs public/models/yumon-pytorch-cp1 with npm run quantize:yumon, then
  scripts/yumon_reference.py --eval-cache (reference-int8.json, reference-int4.json, eval.json).

  Scenario: f32, int8 and int4 side by side on WebGPU
    Given the Yumon comparison page is open with "backend=webgpu"
    When I start the comparison
    And the comparison has finished
    Then every variant's greedy replies match its PyTorch reference
    And the held-out scores match PyTorch's
    And I record the comparison as "yumon-quant-webgpu"
    And I save a screenshot of the comparison as "yumon-quant-webgpu"

  Scenario: The chat page runs the int4 weights
    Given the Yumon page is open with "backend=webgpu&quant=int4&memory=0&temperature=0&max=40&prompt=What is the universe?&prompt=Tell me about friendship."
    When I click Load model
    And Yumon has answered 2 prompts
    Then every reply matches the PyTorch "int4" greedy reference
