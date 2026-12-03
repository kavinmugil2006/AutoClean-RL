from src.environment.reward import calculate_reward


def test_reward_legacy_checks():

    # 1. Improvement should produce positive reward.
    improvement = calculate_reward(
        previous_f1=0.70,
        current_f1=0.80,
        compute_cost=0.10,
        redundancy=0.0,
    )
    assert improvement > 0

    # 2. Performance degradation should reduce reward.
    degradation = calculate_reward(
        previous_f1=0.80,
        current_f1=0.70,
    )
    assert degradation < 0

    # 3. High computational cost should reduce reward.
    cheap = calculate_reward(
        previous_f1=0.70,
        current_f1=0.75,
        compute_cost=0.10,
    )

    expensive = calculate_reward(
        previous_f1=0.70,
        current_f1=0.75,
        compute_cost=0.90,
    )
    assert cheap > expensive

    # 4. Redundant actions should be penalized.
    normal = calculate_reward(
        previous_f1=0.70,
        current_f1=0.70,
    )

    redundant = calculate_reward(
        previous_f1=0.70,
        current_f1=0.70,
        redundancy=1.0,
    )
    assert normal > redundant

    # 5. Invalid actions should receive penalties.
    invalid = calculate_reward(
        previous_f1=0.70,
        current_f1=0.70,
        invalid_action=True,
    )
    assert invalid < normal

    # 6. Repeated actions should receive penalties.
    repeated = calculate_reward(
        previous_f1=0.70,
        current_f1=0.70,
        repeated_action=True,
    )
    assert repeated < normal

    # 7. Invalid score range must be rejected.
    try:
        calculate_reward(previous_f1=1.5, current_f1=0.8)
        raise AssertionError("Invalid F1 score was accepted.")
    except ValueError:
        pass

    print("========== REWARD TEST PASSED ==========")
    print(f"Improvement reward: {improvement:.3f}")
    print(f"Degradation reward: {degradation:.3f}")
    print(f"Cheap action reward: {cheap:.3f}")
    print(f"Expensive action reward: {expensive:.3f}")
    print(f"Normal reward: {normal:.3f}")
    print(f"Redundant reward: {redundant:.3f}")
    print(f"Invalid action reward: {invalid:.3f}")
    print(f"Repeated action reward: {repeated:.3f}")
    print("Input validation: PASSED")
