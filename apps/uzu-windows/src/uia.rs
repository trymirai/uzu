use std::mem::ManuallyDrop;

use windows::Win32::{
    Foundation::{HWND, LPARAM, LRESULT, WPARAM},
    System::Variant::{VARIANT, VARIANT_0, VARIANT_0_0, VARIANT_0_0_0, VT_BSTR, VT_I4},
    UI::Accessibility::{
        IRawElementProviderSimple, IRawElementProviderSimple_Impl, ProviderOptions, ProviderOptions_ServerSideProvider,
        UIA_ControlTypePropertyId, UIA_FrameworkIdPropertyId, UIA_NamePropertyId, UIA_PROPERTY_ID,
        UIA_WindowControlTypeId, UiaHostProviderFromHwnd, UiaReturnRawElementProvider,
    },
};
use windows_core::{BSTR, IUnknown, Result, implement};

#[implement(IRawElementProviderSimple)]
pub struct UzuUiaRootProvider {
    hwnd: HWND,
    window_title: String,
}

impl UzuUiaRootProvider {
    pub fn new(
        hwnd: HWND,
        window_title: String,
    ) -> Self {
        Self {
            hwnd,
            window_title,
        }
    }
}

fn variant_i32(value: i32) -> VARIANT {
    VARIANT {
        Anonymous: VARIANT_0 {
            Anonymous: ManuallyDrop::new(VARIANT_0_0 {
                vt: VT_I4,
                wReserved1: 0,
                wReserved2: 0,
                wReserved3: 0,
                Anonymous: VARIANT_0_0_0 {
                    lVal: value,
                },
            }),
        },
    }
}

fn variant_bstr(value: &str) -> VARIANT {
    VARIANT {
        Anonymous: VARIANT_0 {
            Anonymous: ManuallyDrop::new(VARIANT_0_0 {
                vt: VT_BSTR,
                wReserved1: 0,
                wReserved2: 0,
                wReserved3: 0,
                Anonymous: VARIANT_0_0_0 {
                    bstrVal: ManuallyDrop::new(BSTR::from(value)),
                },
            }),
        },
    }
}

impl IRawElementProviderSimple_Impl for UzuUiaRootProvider_Impl {
    fn ProviderOptions(&self) -> Result<ProviderOptions> {
        Ok(ProviderOptions_ServerSideProvider)
    }

    fn GetPatternProvider(
        &self,
        _pattern_id: windows::Win32::UI::Accessibility::UIA_PATTERN_ID,
    ) -> Result<IUnknown> {
        Err(windows_core::Error::empty())
    }

    fn GetPropertyValue(
        &self,
        property_id: UIA_PROPERTY_ID,
    ) -> Result<VARIANT> {
        if property_id == UIA_ControlTypePropertyId {
            Ok(variant_i32(UIA_WindowControlTypeId.0))
        } else if property_id == UIA_NamePropertyId {
            Ok(variant_bstr(&self.window_title))
        } else if property_id == UIA_FrameworkIdPropertyId {
            Ok(variant_bstr("Direct2D"))
        } else {
            Ok(VARIANT::default())
        }
    }

    fn HostRawElementProvider(&self) -> Result<IRawElementProviderSimple> {
        unsafe { UiaHostProviderFromHwnd(self.hwnd) }
    }
}

pub fn handle_wm_getobject(
    hwnd: HWND,
    wparam: WPARAM,
    lparam: LPARAM,
    window_title: &str,
) -> LRESULT {
    let provider: IRawElementProviderSimple = UzuUiaRootProvider::new(hwnd, window_title.to_string()).into();
    unsafe { UiaReturnRawElementProvider(hwnd, wparam, lparam, &provider) }
}
