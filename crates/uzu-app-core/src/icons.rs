use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum IconId {
    Models,
    Chats,
    NewChat,
    Settings,
    Sidebar,
    CircleArrowDown,
    RotateCw,
    Info,
    Close,
    Ellipsis,
    CircleAlert,
    Zap,
    FileText,
    Pencil,
    Plus,
    Minus,
    Copy,
    Download,
    CircleCheck,
    Heart,
    ArrowUp,
    Eject,
    Play,
    Pause,
    StopSquare,
    Code,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct VectorPath {
    pub d: &'static str,
    pub filled: bool,
    pub stroked: bool,
    pub stroke_width: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct IconVectorSpec {
    pub id: IconId,
    pub view_box_size: f32,
    pub paths: &'static [VectorPath],
}

pub fn icon_spec(id: IconId) -> IconVectorSpec {
    match id {
        IconId::Models => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M17 4H7C5.34315 4 4 5.34315 4 7V17C4 18.6569 5.34315 20 7 20H17C18.6569 20 20 18.6569 20 17V7C20 5.34315 18.6569 4 17 4Z",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Chats => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M12.375 1.875C9.78998 1.87773 7.31161 2.90584 5.48372 4.73372C3.65584 6.56161 2.62773 9.03998 2.625 11.625V19.5C2.625 19.9973 2.82254 20.4742 3.17417 20.8258C3.52581 21.1775 4.00272 21.375 4.5 21.375H12.375C14.9609 21.375 17.4408 20.3478 19.2693 18.5193C21.0978 16.6908 22.125 14.2109 22.125 11.625C22.125 9.03914 21.0978 6.55919 19.2693 4.73071C17.4408 2.90223 14.9609 1.875 12.375 1.875ZM12.375 19.125H4.875V11.625C4.875 10.1416 5.31487 8.69159 6.13898 7.45822C6.96309 6.22485 8.13443 5.26356 9.50487 4.6959C10.8753 4.12825 12.3833 3.97972 13.8382 4.26911C15.293 4.5585 16.6294 5.27281 17.6783 6.3217C18.7272 7.37059 19.4415 8.70697 19.7309 10.1618C20.0203 11.6167 19.8718 13.1247 19.3041 14.4951C18.7364 15.8656 17.7751 17.0369 16.5418 17.861C15.3084 18.6851 13.8584 19.125 12.375 19.125Z",
                filled: true,
                stroked: false,
                stroke_width: 0.0,
            }],
        },
        IconId::NewChat => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M19.6213 4.12135L19.8787 4.37872C21.0503 5.55029 21.0503 7.44978 19.8787 8.62136L8.37868 20.1214C7.81607 20.684 7.05301 21 6.25736 21H3V17.7427C3 16.947 3.31607 16.184 3.87868 15.6214L15.3787 4.12136C16.5503 2.94978 18.4497 2.94978 19.6213 4.12135Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M14 21H21",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Settings => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M9.671 4.136C9.7261 3.55634 9.99533 3.01804 10.4261 2.62628C10.8569 2.23451 11.4182 2.01743 12.0005 2.01743C12.5828 2.01743 13.1441 2.23451 13.5749 2.62628C14.0057 3.01804 14.2749 3.55634 14.33 4.136C14.3631 4.51045 14.486 4.87142 14.6881 5.18834C14.8903 5.50526 15.1659 5.76881 15.4915 5.95668C15.8171 6.14454 16.1831 6.2512 16.5587 6.26762C16.9343 6.28404 17.3082 6.20973 17.649 6.051C18.1781 5.81078 18.7777 5.77602 19.331 5.95348C19.8843 6.13095 20.3518 6.50795 20.6425 7.0111C20.9332 7.51426 21.0263 8.10757 20.9036 8.67557C20.781 9.24357 20.4514 9.74561 19.979 10.084C19.6714 10.2998 19.4203 10.5866 19.2469 10.92C19.0736 11.2534 18.983 11.6237 18.983 11.9995C18.983 12.3753 19.0736 12.7456 19.2469 13.079C19.4203 13.4124 19.6714 13.6992 19.979 13.915C20.4514 14.2534 20.781 14.7554 20.9036 15.3234C21.0263 15.8914 20.9332 16.4847 20.6425 16.9879C20.3518 17.491 19.8843 17.868 19.331 18.0455C18.7777 18.223 18.1781 18.1882 17.649 17.948C17.3082 17.7893 16.9343 17.715 16.5587 17.7314C16.1831 17.7478 15.8171 17.8545 15.4915 18.0423C15.1659 18.2302 14.8903 18.4937 14.6881 18.8107C14.486 19.1276 14.3631 19.4885 14.33 19.863C14.2749 20.4427 14.0057 20.981 13.5749 21.3727C13.1441 21.7645 12.5828 21.9816 12.0005 21.9816C11.4182 21.9816 10.8569 21.7645 10.4261 21.3727C9.99533 20.981 9.7261 20.4427 9.671 19.863C9.63794 19.4884 9.5151 19.1273 9.31286 18.8103C9.11063 18.4932 8.83497 18.2296 8.50923 18.0417C8.18349 17.8538 7.81727 17.7472 7.44158 17.7309C7.06589 17.7146 6.6918 17.7891 6.351 17.948C5.82189 18.1882 5.22233 18.223 4.669 18.0455C4.11567 17.868 3.64817 17.491 3.35748 16.9879C3.06679 16.4847 2.97371 15.8914 3.09636 15.3234C3.219 14.7554 3.5486 14.2534 4.021 13.915C4.32862 13.6992 4.57973 13.4124 4.75309 13.079C4.92645 12.7456 5.01695 12.3753 5.01695 11.9995C5.01695 11.6237 4.92645 11.2534 4.75309 10.92C4.57973 10.5866 4.32862 10.2998 4.021 10.084C3.54926 9.74544 3.22025 9.24359 3.0979 8.67598C2.97555 8.10837 3.06861 7.51554 3.35898 7.01271C3.64936 6.50988 4.11631 6.13298 4.66909 5.95524C5.22187 5.7775 5.82098 5.81163 6.35 6.051C6.69076 6.20973 7.06474 6.28404 7.4403 6.26762C7.81586 6.2512 8.18193 6.14454 8.50754 5.95668C8.83314 5.76881 9.10869 5.50526 9.31086 5.18834C9.51304 4.87142 9.63588 4.51045 9.669 4.136",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M12 15C13.6569 15 15 13.6569 15 12C15 10.3431 13.6569 9 12 9C10.3431 9 9 10.3431 9 12C9 13.6569 10.3431 15 12 15Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Sidebar => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M6 5.16H18C19.458 5.16 20.64 6.34197 20.64 7.8V16.2C20.64 17.658 19.458 18.84 18 18.84H6C4.54197 18.84 3.36 17.658 3.36 16.2V7.8C3.36 6.34197 4.54197 5.16 6 5.16Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 1.92,
                },
                VectorPath {
                    d: "M9 5V19",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::CircleArrowDown => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M12 21C7.02944 21 3 16.9706 3 12C3 7.02944 7.02944 3 12 3C16.9706 3 21 7.02944 21 12C21 16.9706 16.9706 21 12 21Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M12 8V16M12 16L15 13M12 16L9 13",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::RotateCw => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M21 12C21 13.78 20.4721 15.5201 19.4832 17.0001C18.4943 18.4802 17.0887 19.6337 15.4441 20.3149C13.7996 20.9961 11.99 21.1743 10.2442 20.827C8.4984 20.4798 6.8947 19.6226 5.636 18.364C4.3774 17.1053 3.5202 15.5017 3.1729 13.7558C2.8257 12.01 3.0039 10.2004 3.6851 8.5558C4.3663 6.9113 5.5198 5.5057 6.9999 4.5168C8.4799 3.5278 10.22 3 12 3C14.52 3 16.93 4 18.74 5.74L21 8",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M21 3V8H16.0001",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Info => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M11 11H12V16M21 12C21 16.9706 16.9706 21 12 21C7.02944 21 3 16.9706 3 12C3 7.02944 7.02944 3 12 3C16.9706 3 21 7.02944 21 12Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M12 7.25C11.5858 7.25 11.25 7.58579 11.25 8C11.25 8.41421 11.5858 8.75 12 8.75C12.4142 8.75 12.75 8.41421 12.75 8C12.75 7.58579 12.4142 7.25 12 7.25Z",
                    filled: true,
                    stroked: true,
                    stroke_width: 0.5,
                },
            ],
        },
        IconId::Close => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M8 8L16 16M16 8L8 16",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Ellipsis => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M12 13C12.5523 13 13 12.5523 13 12C13 11.4477 12.5523 11 12 11C11.4477 11 11 11.4477 11 12C11 12.5523 11.4477 13 12 13Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M20 13C20.5523 13 21 12.5523 21 12C21 11.4477 20.5523 11 20 11C19.4477 11 19 11.4477 19 12C19 12.5523 19.4477 13 20 13Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M4 13C4.55228 13 5 12.5523 5 12C5 11.4477 4.55228 11 4 11C3.44772 11 3 11.4477 3 12C3 12.5523 3.44772 13 4 13Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::CircleAlert => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M12 22C17.5229 22 22.0001 17.5229 22.0001 12C22.0001 6.4771 17.5229 2 12 2C6.4772 2 2 6.4771 2 12C2 17.5229 6.4772 22 12 22Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M12 8V12",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M12 16H12.01",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Zap => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M15.914 4C16.0271 3.67936 16.028 3.3298 15.9164 3.00861C15.8049 2.68743 15.5875 2.41367 15.2999 2.23224C15.0124 2.0508 14.6717 1.97244 14.3338 2.01001C13.9958 2.04757 13.6807 2.19884 13.44 2.439L4.43999 11.439C4.23013 11.6487 4.08718 11.916 4.02921 12.2069C3.97125 12.4979 4.00087 12.7995 4.11433 13.0737C4.2278 13.3478 4.42001 13.5821 4.66665 13.747C4.9133 13.9119 5.2033 13.9999 5.49999 14H9.50199C9.58186 14.0001 9.66055 14.0193 9.73147 14.0561C9.80238 14.0929 9.86345 14.1461 9.90958 14.2113C9.9557 14.2765 9.98552 14.3518 9.99655 14.4309C10.0076 14.5101 9.9995 14.5907 9.97299 14.666L8.08599 20C7.97279 20.3207 7.97198 20.6704 8.08366 20.9917C8.19535 21.313 8.41291 21.5868 8.70066 21.7681C8.9884 21.9495 9.32925 22.0277 9.66727 21.9899C10.0053 21.9521 10.3204 21.8005 10.561 21.56L19.561 12.56C19.7706 12.3502 19.9132 12.0829 19.971 11.792C20.0287 11.5011 19.9989 11.1997 19.8854 10.9257C19.7718 10.6517 19.5796 10.4176 19.333 10.2528C19.0864 10.088 18.7966 10.0001 18.5 10H14.503C14.4229 10.0001 14.344 9.98099 14.2728 9.94424C14.2017 9.90749 14.1404 9.85419 14.0941 9.78882C14.0479 9.72345 14.018 9.64793 14.007 9.56861C13.996 9.48928 14.0042 9.40848 14.031 9.333L15.914 4Z",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::FileText => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M5 6C5 4.34315 6.34315 3 8 3H16C17.6569 3 19 4.34315 19 6V18C19 19.6569 17.6569 21 16 21H8C6.34315 21 5 19.6569 5 18V6Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M9 7H15",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M9 11H15",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M9 15H11",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Pencil => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M20.2213 4.1213L20.4787 4.3787C21.6503 5.5503 21.6503 7.4498 20.4787 8.6214L8.9787 20.1214C8.4161 20.684 7.653 21 6.8574 21H3.6V17.7427C3.6 16.947 3.9161 16.184 4.4787 15.6214L15.9787 4.1214C17.1503 2.9498 19.0496 2.9498 20.2213 4.1213Z",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Plus => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M12 5.5V18.5M5.5 12H18.5",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Minus => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M5.5 12H18.5",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Copy => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M20 8H10C8.8955 8 8 8.8955 8 10V20C8 21.1045 8.8955 22 10 22H20C21.1045 22 22.0001 21.1045 22.0001 20V10C22.0001 8.8955 21.1045 8 20 8Z",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M4 16C2.9 16 2 15.1 2 14V4C2 2.9 2.9 2 4 2H14C15.1001 2 16.0001 2.9 16.0001 4",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Download => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M4 14C4.55228 14 5 14.4477 5 15V17C5 18.1046 5.89543 19 7 19H17C18.1046 19 19 18.1046 19 17V15C19 14.4477 19.4477 14 20 14C20.5523 14 21 14.4477 21 15V17C21 19.2091 19.2091 21 17 21H7C4.79086 21 3 19.2091 3 17V15C3 14.4477 3.44772 14 4 14Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
                VectorPath {
                    d: "M12 15.5C12.2652 15.5 12.5196 15.3946 12.7071 15.2071L16.2071 11.7071C16.5976 11.3166 16.5976 10.6834 16.2071 10.2929C15.8166 9.90237 15.1834 9.90237 14.7929 10.2929L13 12.0858V4C13 3.44771 12.5523 3 12 3C11.4477 3 11 3.44771 11 4V12.0858L9.20711 10.2929C8.81658 9.90237 8.18342 9.90237 7.79289 10.2929C7.40237 10.6834 7.40237 11.3166 7.79289 11.7071L11.2929 15.2071C11.4804 15.3946 11.7348 15.5 12 15.5Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
            ],
        },
        IconId::CircleCheck => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M12 22C17.5228 22 22 17.5228 22 12C22 6.47715 17.5228 2 12 2C6.47715 2 2 6.47715 2 12C2 17.5228 6.47715 22 12 22Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
                VectorPath {
                    d: "M15 9.5L10.5 15L8.5 13",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
        IconId::Heart => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M12 21s-7.5-4.6-9.6-9.2C.9 8.5 3 4.5 6.7 4.5c2.1 0 3.6 1.2 4.3 2.4h2c.7-1.2 2.2-2.4 4.3-2.4 3.7 0 5.8 4 4.3 7.3C19.5 16.4 12 21 12 21z",
                filled: true,
                stroked: false,
                stroke_width: 0.0,
            }],
        },
        IconId::ArrowUp => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M12 19V5M5 12L12 5L19 12",
                filled: false,
                stroked: true,
                stroke_width: 2.0,
            }],
        },
        IconId::Eject => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M5 19H19",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M5 15L12 6L19 15H5Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
            ],
        },
        IconId::Play => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M6 4L20 12L6 20V4Z",
                filled: true,
                stroked: false,
                stroke_width: 0.0,
            }],
        },
        IconId::Pause => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M6 4H10V20H6V4Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
                VectorPath {
                    d: "M14 4H18V20H14V4Z",
                    filled: true,
                    stroked: false,
                    stroke_width: 0.0,
                },
            ],
        },
        IconId::StopSquare => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[VectorPath {
                d: "M6 6H18V18H6V6Z",
                filled: true,
                stroked: false,
                stroke_width: 0.0,
            }],
        },
        IconId::Code => IconVectorSpec {
            id,
            view_box_size: 24.0,
            paths: &[
                VectorPath {
                    d: "M16 18L22 12L16 6",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
                VectorPath {
                    d: "M8 6L2 12L8 18",
                    filled: false,
                    stroked: true,
                    stroke_width: 2.0,
                },
            ],
        },
    }
}
