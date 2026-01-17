using UnityEngine;

public class FPSLimiter : MonoBehaviour
{
    void Awake()
    {
    #if UNITY_EDITOR
            QualitySettings.vSyncCount = 0;  // VSync must be disabled
            Application.targetFrameRate = 50;  // 50 FPS
    #endif
    }
}
