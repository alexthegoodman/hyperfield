Feature: The playground trains networks end to end with live widgets

  Scenario Outline: XOR learns on <backend>
    Given the playground is open with "backend=<backend>&autorun=xor"
    When the "xor" demo finishes
    Then the page is running on the "<backend>" backend
    And the XOR predictions round to 0, 1, 1, 0
    And I save a screenshot of the "xor" section as "xor-<backend>"

    Examples:
      | backend |
      | webgpu  |
      | cpu     |

  Scenario: MNIST trains for one epoch on WebGPU
    Given the playground is open with "backend=webgpu&autorun=mnist&epochs=1"
    When the "mnist" demo finishes
    Then the page is running on the "webgpu" backend
    And I record the MNIST result as "mnist-webgpu"
    And I save a screenshot of the "mnist" section as "mnist-webgpu"
    And the MNIST test accuracy is above 0.93

  Scenario: MNIST keeps improving over three epochs on WebGPU
    Given the playground is open with "backend=webgpu&autorun=mnist&epochs=3"
    When the "mnist" demo finishes
    Then I record the MNIST result as "mnist-webgpu-3ep"
    And the MNIST test accuracy is above 0.965

  Scenario: MNIST trains for one epoch on the CPU reference backend
    Given the playground is open with "backend=cpu&autorun=mnist&epochs=1"
    When the "mnist" demo finishes
    Then the page is running on the "cpu" backend
    And I record the MNIST result as "mnist-cpu"
    And the MNIST test accuracy is above 0.93
