#pragma once

#include "CoreMinimal.h"
#include "Components/ActorComponent.h"
#include "TinyNedoComponent.generated.h"

class USkeletalMeshComponent;

USTRUCT(BlueprintType)
struct FTinyNedoCapsule
{
    GENERATED_BODY()

    UPROPERTY(EditAnywhere, BlueprintReadWrite) FVector PointA = FVector::ZeroVector;
    UPROPERTY(EditAnywhere, BlueprintReadWrite) FVector PointB = FVector::ZeroVector;
    UPROPERTY(EditAnywhere, BlueprintReadWrite) float Radius = 0.12f;
    UPROPERTY(EditAnywhere, BlueprintReadWrite) FVector Velocity = FVector::ZeroVector;
};

/**
 * Drop-in Unreal Engine 5 component driving Tiny-NeDO v2 (22.5 KB FP16 SRAM,
 * 2-level V-cycle) on UE5's Render Dependency Graph (FRDGBuilder).
 */
UCLASS(ClassGroup=(Physics), meta=(BlueprintSpawnableComponent))
class TINYNEDO_API UTinyNedoComponent : public UActorComponent
{
    GENERATED_BODY()

public:
    UTinyNedoComponent();

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Solver")
    int32 Substeps = 2;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Solver")
    int32 Iterations = 8;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Material")
    float StretchMu = 30.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Material")
    float WarpScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Material")
    float WeftScale = 1.0f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Wind")
    FVector WindVelocity = FVector(1.5f, 0.0f, -3.5f);

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Wind")
    float WindDrag = 0.24f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Wind")
    float WindLift = 0.12f;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Rigging")
    TObjectPtr<USkeletalMeshComponent> TargetSkeleton = nullptr;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Rigging")
    FName PinBoneName = NAME_None;

    UPROPERTY(EditAnywhere, BlueprintReadWrite, Category="TinyNeDO|Rigging")
    TArray<FTinyNedoCapsule> DynamicCapsules;

    virtual void TickComponent(float DeltaTime, ELevelTick TickType, FActorComponentTickFunction* ThisTickFunction) override;
};
