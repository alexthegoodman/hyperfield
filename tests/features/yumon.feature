Feature: The Yumon decoder runs inference from its PyTorch checkpoint
  Needs public/models/yumon-pytorch-cp1 (npm run link:yumon, then scripts/yumon_reference.py).

  Scenario: Nothing is downloaded until Load model is clicked
    Given the Yumon page is open with "backend=webgpu"
    Then no model files have been downloaded
    And the Load button offers the int8 weights with their size
    And I save a screenshot of the page as "yumon-not-loaded"
    When I click Load model
    Then the page loads only the "int8" weights

  Scenario Outline: Greedy replies match PyTorch on <backend> (KV cache <kv>)
    Given the Yumon page is open with "backend=<backend>&quant=f32&kv=<kv>&temperature=0&max=40&prompt=How do plants grow?&prompt=What is the universe?"
    When I click Load model
    And Yumon has answered 2 prompts
    Then the page is running Yumon on the "<backend>" backend
    And every reply matches the PyTorch greedy reference
    And I record the Yumon result as "yumon-<backend>-kv<kv>"

    Examples:
      | backend | kv |
      | webgpu  | 1  |
      | webgpu  | 0  |
      | cpu     | 1  |

  Scenario: Sampled chat on WebGPU with the default int8 weights
    Given the Yumon page is open with "backend=webgpu&temperature=0.9&seed=7&prompt=Tell me about friendship.&prompt=Should I start a business?&prompt=What should I do today?"
    When I click Load model
    And Yumon has answered 3 prompts
    Then every reply is non-empty text
    And I record the Yumon result as "yumon-webgpu-sampled"
    And I save a screenshot of the Yumon chat as "yumon-webgpu"
